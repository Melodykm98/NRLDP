import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from argparse import Namespace
import yaml
import esm
import os
import pandas as pd
import numpy as np
from rdkit import Chem
import multiprocessing as mp
import argparse

from tokenizer import MolTranBertTokenizer
from train_pubchem_light import LightningModule
from model import MolFormerFeatureExtractor, FusionClassifier, CombinedModel
from fast_transformers.masking import LengthMask as LM
from Bio import SeqIO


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


def load_fasta(fasta_file):
    protein_sequences = {}
    for record in SeqIO.parse(fasta_file, "fasta"):
        protein_sequences[record.id] = str(record.seq)
    return protein_sequences


def precompute_protein_features(protein_sequences, esm_model, alphabet, device):
    protein_features = {}
    batch_converter = alphabet.get_batch_converter()
    for protein_name, protein_seq in protein_sequences.items():
        data = [(protein_name, protein_seq)]
        batch_labels, batch_strs, batch_tokens = batch_converter(data)
        batch_tokens = batch_tokens.to(device)
        with torch.no_grad():
            results = esm_model(batch_tokens, repr_layers=[33], return_contacts=True)
            token_representations = results["representations"][33]
            protein_feature = token_representations.mean(dim=1).squeeze().cpu().numpy()
            protein_features[protein_name] = protein_feature
    torch.cuda.empty_cache()
    return protein_features


class ProteinLigandDataset(torch.utils.data.Dataset):
    def __init__(self, csv_file, protein_features, tokenizer):
        self.df = pd.read_csv(csv_file)
        self.tokenizer = tokenizer
        self.protein_features = protein_features

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        smiles = row['canonical_smiles']
        protein = row['protein']
        label = row['label']
        protein_feature = self.protein_features[protein]
        return smiles, protein_feature, label


def collate_fn(batch):
    smiles_list, protein_features, labels = zip(*batch)
    enc = tokenizer.batch_encode_plus(
        smiles_list,
        padding='max_length',
        max_length=150,
        truncation=True,
        add_special_tokens=True
    )
    return (
        torch.tensor(enc['input_ids']),
        torch.tensor(enc['attention_mask']),
        torch.tensor(np.array(protein_features), dtype=torch.float32),
        torch.tensor(labels)
    )


def create_model_fn(molformer_config, tokenizer_vocab, ckpt_path, mol_dim, protein_dim, hidden_dim,
                    num_heads=8, num_classes=2, fusion_method='bidirectional'):
    lm = LightningModule(molformer_config, tokenizer_vocab).load_from_checkpoint(
        ckpt_path, config=molformer_config, vocab=tokenizer_vocab)
    mol_extractor = MolFormerFeatureExtractor(lm)
    for param in lm.parameters():
        param.requires_grad = False
    classifier = FusionClassifier(
        mol_dim=mol_dim, protein_dim=protein_dim, hidden_dim=hidden_dim,
        num_heads=num_heads, num_classes=num_classes, fusion_method=fusion_method)
    model = CombinedModel(mol_extractor, classifier)
    return model


def print_trainable_parameters(model):
    trainable_params = 0
    all_params = 0
    for _, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(f"trainable params: {trainable_params} / all params: {all_params} "
          f"({100 * trainable_params / all_params:.2f}%)")


if __name__ == '__main__':
    argparser = argparse.ArgumentParser(
        description='Stage II: Ligand-Target Interaction Prediction via MoLFormer + ESM-2 Cross-Attention')
    argparser.add_argument('--hparams', type=str, required=True,
                           help='Path to MoLFormer hparams.yaml')
    argparser.add_argument('--ckpt', type=str, required=True,
                           help='Path to pretrained MoLFormer checkpoint (.ckpt)')
    argparser.add_argument('--gpuid', type=str, default='0',
                           help='GPU device id')
    argparser.add_argument('--train_csv', type=str, required=True,
                           help='Path to training CSV file')
    argparser.add_argument('--fasta', type=str, required=True,
                           help='Path to protein FASTA file')
    argparser.add_argument('--epochs', type=int, default=200,
                           help='Number of training epochs')
    argparser.add_argument('--batch_size', type=int, default=2048,
                           help='Batch size')
    argparser.add_argument('--lr', type=float, default=1e-3,
                           help='Learning rate')
    argparser.add_argument('--save_dir', type=str, default='./model_save/',
                           help='Directory to save model checkpoints')
    argparser.add_argument('--save_every', type=int, default=10,
                           help='Save checkpoint every N epochs')
    argparser.add_argument('--num_workers', type=int, default=28,
                           help='Number of workers for data loading')
    argparser.add_argument('--mol_feature_dim', type=int, default=768,
                           help='MoLFormer feature dimension')
    argparser.add_argument('--protein_feature_dim', type=int, default=1280,
                           help='ESM-2 feature dimension')
    argparser.add_argument('--hidden_dim', type=int, default=512,
                           help='Hidden dimension for fusion')
    argparser.add_argument('--dropout', type=float, default=0.1,
                           help='Dropout rate')
    args = argparser.parse_args()

    with open(args.hparams, 'r') as f:
        molformer_config = Namespace(**yaml.safe_load(f))

    device = torch.device(f"cuda:{args.gpuid}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = MolTranBertTokenizer('bert_vocab.txt')

    print("Loading ESM-2 model...")
    esm_model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    esm_model = esm_model.to(device)
    esm_model.eval()

    # Load and preprocess training data
    train_df = mp_pool(pd.read_csv(args.train_csv), num_workers=args.num_workers)
    print(f"Loaded {len(train_df)} training samples")

    protein_sequences = load_fasta(args.fasta)
    print(f"Loaded {len(protein_sequences)} protein sequences")

    # Filter out samples without protein sequences
    valid_proteins = set(protein_sequences.keys())
    train_df = train_df[train_df['protein'].isin(valid_proteins)].reset_index(drop=True)
    print(f"{len(train_df)} samples after filtering missing proteins")

    print("Precomputing protein features...")
    protein_features = precompute_protein_features(protein_sequences, esm_model, alphabet, device)
    print(f"Extracted features for {len(protein_features)} proteins")

    train_dataset = ProteinLigandDataset(args.train_csv, protein_features, tokenizer)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=True)

    # Create model
    print("Creating fusion model...")
    model = create_model_fn(
        molformer_config=molformer_config, tokenizer_vocab=tokenizer.vocab,
        ckpt_path=args.ckpt, mol_dim=args.mol_feature_dim,
        protein_dim=args.protein_feature_dim, hidden_dim=args.hidden_dim,
        num_classes=2, fusion_method='bidirectional')
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    print_trainable_parameters(model)
    os.makedirs(args.save_dir, exist_ok=True)

    print('Start training...')
    for epoch in range(args.epochs):
        st = time.time()
        model.train()
        total_loss = 0

        for batch in train_loader:
            input_ids, attention_mask, protein_feat, labels = [x.to(device) for x in batch]
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask, protein_feat)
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
            torch.save({'model_state_dict': model.state_dict()}, model_path)
            print(f'  Checkpoint saved to {model_path}')

    # Save final model
    final_path = f'{args.save_dir}/final_model.pth'
    torch.save({'model_state_dict': model.state_dict()}, final_path)
    print(f'Training complete. Final model saved to {final_path}')
