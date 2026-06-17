import torch
import pandas as pd
import argparse
import yaml
from argparse import Namespace
from model import CombinedModel, MolFormerFeatureExtractor, FusionClassifier
from data_loader import create_data_loaders
from tokenizer import MolTranBertTokenizer
from train_pubchem_light import LightningModule
import esm
from sklearn.metrics import matthews_corrcoef, accuracy_score


def extract_false_positives(checkpoint_path, test_csv, hparams_path, ckpt_path,
                             fasta_file, train_csv, output_path, mol_dim=768,
                             protein_dim=1280, hidden_dim=512, gpuid='0'):
    device = torch.device(f"cuda:{gpuid}" if torch.cuda.is_available() else "cpu")

    tokenizer = MolTranBertTokenizer('bert_vocab.txt')
    esm_model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    esm_model = esm_model.to(device)
    esm_model.eval()

    # Load MoLFormer config
    with open(hparams_path, 'r') as f:
        molformer_config = Namespace(**yaml.safe_load(f))

    # Create data loader
    train_loader = create_data_loaders(
        train_csv=train_csv,
        fasta_file=fasta_file,
        tokenizer=tokenizer,
        esm_model=esm_model,
        alphabet=alphabet,
        batch_size=400,
        num_workers=4,
        device=device
    )

    # Create test data loader
    test_loader = create_data_loaders(
        train_csv=test_csv,
        fasta_file=fasta_file,
        tokenizer=tokenizer,
        esm_model=esm_model,
        alphabet=alphabet,
        batch_size=400,
        num_workers=4,
        device=device
    )

    # Create model
    lm = LightningModule(molformer_config, tokenizer.vocab).load_from_checkpoint(
        ckpt_path, config=molformer_config, vocab=tokenizer.vocab)
    mol_extractor = MolFormerFeatureExtractor(lm)
    for param in lm.parameters():
        param.requires_grad = False
    classifier = FusionClassifier(
        mol_dim=mol_dim, protein_dim=protein_dim, hidden_dim=hidden_dim,
        num_heads=8, num_classes=2, fusion_method='bidirectional')
    model = CombinedModel(mol_extractor, classifier)
    model = model.to(device)
    model.eval()

    # Load trained checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint['model_state_dict']
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    model.load_state_dict(new_state_dict)

    def predict(data_loader):
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in data_loader:
                input_ids, attention_mask, protein_features, labels = [x.to(device) for x in batch]
                outputs = model(input_ids, attention_mask, protein_features)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        return all_preds, all_labels

    train_preds, train_labels = predict(train_loader)
    train_acc = accuracy_score(train_labels, train_preds)
    train_mcc = matthews_corrcoef(train_labels, train_preds)
    print(f'  Train Acc: {train_acc:.3f} | Train MCC: {train_mcc:.3f}')

    test_preds, test_labels = predict(test_loader)
    test_acc = accuracy_score(test_labels, test_preds)
    test_mcc = matthews_corrcoef(test_labels, test_preds)
    print(f'  Test Acc: {test_acc:.3f} | Test MCC: {test_mcc:.3f}')

    test_df = pd.read_csv(test_csv)
    results_df = test_df.copy()
    results_df['predicted_label'] = test_preds
    results_df['true_label'] = test_labels

    false_positives = results_df[
        (results_df['true_label'] == 0) & (results_df['predicted_label'] == 1)
    ]

    output_df = false_positives[['smiles', 'protein']].copy()
    output_df.columns = ['smile', 'target']
    output_df.to_csv(output_path, index=False)

    print(f"Found {len(false_positives)} negatives predicted as positive")
    print(f"Saved to: {output_path}")

    return output_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Stage II: Extract False Positives from Trained Model')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--test_csv', type=str, required=True,
                        help='Path to test CSV file')
    parser.add_argument('--hparams', type=str, required=True,
                        help='Path to MoLFormer hparams.yaml')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Path to pretrained MoLFormer checkpoint')
    parser.add_argument('--fasta', type=str, required=True,
                        help='Path to protein FASTA file')
    parser.add_argument('--train_csv', type=str, required=True,
                        help='Path to training CSV file')
    parser.add_argument('--output', type=str, default='false_positives.csv',
                        help='Output file path')
    parser.add_argument('--gpuid', type=str, default='0')
    parser.add_argument('--mol_feature_dim', type=int, default=768)
    parser.add_argument('--protein_feature_dim', type=int, default=1280)
    parser.add_argument('--hidden_dim', type=int, default=512)

    args = parser.parse_args()

    extract_false_positives(
        checkpoint_path=args.checkpoint,
        test_csv=args.test_csv,
        hparams_path=args.hparams,
        ckpt_path=args.ckpt,
        fasta_file=args.fasta,
        train_csv=args.train_csv,
        output_path=args.output,
        mol_dim=args.mol_feature_dim,
        protein_dim=args.protein_feature_dim,
        hidden_dim=args.hidden_dim,
        gpuid=args.gpuid
    )
