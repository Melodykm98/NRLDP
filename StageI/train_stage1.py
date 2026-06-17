import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from argparse import Namespace
import yaml
from tokenizer.tokenizer import MolTranBertTokenizer
from train_pubchem_light import LightningModule
from fast_transformers.masking import LengthMask as LM
import pandas as pd
from rdkit import Chem
import numpy as np
import argparse
import multiprocessing as mp
import os


def canonicalize_smiles(s):
    try:
        return Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True, isomericSmiles=True)
    except:
        return None


def mp_pool(df, num_workers=26):
    with mp.Pool(processes=num_workers) as pool:
        df['canonical_smiles'] = pool.map(canonicalize_smiles, df['smiles'])
    df = df.dropna(subset=['canonical_smiles']).reset_index(drop=True)
    return df


class Classifier(nn.Module):
    def __init__(self, input_dim, num_classes=2, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, input_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.relu1 = nn.GELU()
        self.fc2 = nn.Linear(input_dim, input_dim)
        self.dropout2 = nn.Dropout(dropout)
        self.relu2 = nn.GELU()
        self.final = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        x_out = self.relu1(self.dropout1(self.fc1(x)))
        x_out = x_out + x
        z = self.relu2(self.dropout2(self.fc2(x_out)))
        return self.final(z + x_out)


class CombinedModel(nn.Module):
    def __init__(self, lm_model, classifier):
        super().__init__()
        self.lm = lm_model
        self.classifier = classifier

    def forward(self, input_ids, attention_mask):
        token_embeddings = self.lm.blocks(
            self.lm.tok_emb(input_ids),
            length_mask=LM(attention_mask.sum(-1)))

        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        embeddings = torch.sum(token_embeddings * mask_expanded, 1) / torch.clamp(mask_expanded.sum(1), min=1e-9)

        return self.classifier(embeddings)


def print_trainable_parameters(model):
    trainable_params = 0
    all_params = 0
    for _, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(f"trainable params: {trainable_params} / all params: {all_params} "
          f"({100 * trainable_params / all_params:.2f}%)")


def collate_fn(batch):
    smiles, labels = zip(*batch)
    enc = tokenizer.batch_encode_plus(smiles, padding=True, add_special_tokens=True)
    return (
        torch.tensor(enc['input_ids']),
        torch.tensor(enc['attention_mask']),
        torch.tensor(labels)
    )


if __name__ == '__main__':
    argparser = argparse.ArgumentParser(
        description='Stage I: Pan-NR Ligand Screening via MoLFormer Fine-tuning')
    argparser.add_argument('--hparams', type=str, required=True,
                           help='Path to MoLFormer hparams.yaml')
    argparser.add_argument('--ckpt', type=str, required=True,
                           help='Path to pretrained MoLFormer checkpoint (.ckpt)')
    argparser.add_argument('--gpuid', type=str, default='0',
                           help='GPU device id')
    argparser.add_argument('--train_csv', type=str, required=True,
                           help='Path to training CSV file')
    argparser.add_argument('--epochs', type=int, default=300,
                           help='Number of training epochs')
    argparser.add_argument('--batch_size', type=int, default=512,
                           help='Batch size')
    argparser.add_argument('--lr', type=float, default=1e-3,
                           help='Learning rate')
    argparser.add_argument('--save_dir', type=str, default='./model_save/',
                           help='Directory to save model checkpoints')
    argparser.add_argument('--save_every', type=int, default=10,
                           help='Save checkpoint every N epochs')
    argparser.add_argument('--num_workers', type=int, default=26,
                           help='Number of workers for data loading')
    args = argparser.parse_args()

    with open(args.hparams, 'r') as f:
        config = Namespace(**yaml.safe_load(f))

    tokenizer = MolTranBertTokenizer('bert_vocab.txt')
    device = torch.device(f"cuda:{args.gpuid}" if torch.cuda.is_available() else "cpu")

    # Load and preprocess training data
    train_df = mp_pool(pd.read_csv(args.train_csv), num_workers=args.num_workers)
    print(f"Loaded {len(train_df)} training samples")

    train_loader = DataLoader(
        list(zip(train_df.canonical_smiles, train_df.labels)),
        batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=True)

    # Load pretrained MoLFormer
    print('Loading MoLFormer checkpoint...')
    lm = LightningModule(config, tokenizer.vocab).load_from_checkpoint(
        args.ckpt, config=config, vocab=tokenizer.vocab)

    for param in lm.parameters():
        param.requires_grad = False

    classifier = Classifier(input_dim=config.n_embd)
    combined_model = CombinedModel(lm, classifier).to(device)

    optimizer = optim.Adam(combined_model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    print_trainable_parameters(combined_model)
    os.makedirs(args.save_dir, exist_ok=True)

    print('Start training...')
    for epoch in range(args.epochs):
        st = time.time()
        combined_model.train()
        total_loss = 0

        for batch in train_loader:
            input_ids, attention_mask, labels = [x.to(device) for x in batch]
            optimizer.zero_grad()
            outputs = combined_model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        end = time.time()

        print(f'Epoch {epoch + 1}/{args.epochs} | '
              f'Loss: {avg_loss:.4f} | Time: {end - st:.2f}s')

        if (epoch + 1) % args.save_every == 0:
            model_path = f'{args.save_dir}/epoch{epoch + 1}_model.pth'
            torch.save({'model_state_dict': combined_model.state_dict()}, model_path)
            print(f'  Checkpoint saved to {model_path}')

    # Save final model
    final_path = f'{args.save_dir}/final_model.pth'
    torch.save({'model_state_dict': combined_model.state_dict()}, final_path)
    print(f'Training complete. Final model saved to {final_path}')
