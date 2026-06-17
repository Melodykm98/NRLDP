import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from rdkit import Chem
import esm
import numpy as np
from tokenizer import MolTranBertTokenizer
from Bio import SeqIO
import multiprocessing as mp
import time


def canonicalize_smiles(smiles):
    try:
        return Chem.MolToSmiles(Chem.MolFromSmiles(smiles), canonical=True, isomericSmiles=True)
    except:
        return None


class ProteinLigandDataset(Dataset):
    def __init__(self, csv_file, fasta_file, tokenizer, esm_model, alphabet, max_length=150, num_workers=None, device=None):
        self.df = pd.read_csv(csv_file)
        self.tokenizer = tokenizer
        self.esm_model = esm_model
        self.batch_converter = alphabet.get_batch_converter()
        self.max_length = max_length
        self.num_workers = num_workers or min(mp.cpu_count(), 32)
        self.device = device

        self.protein_sequences = self._load_fasta(fasta_file)
        self._preprocess_data()
        self.protein_features = self._precompute_protein_features()

    def _load_fasta(self, fasta_file):
        protein_sequences = {}
        for record in SeqIO.parse(fasta_file, "fasta"):
            protein_sequences[record.id] = str(record.seq)
        return protein_sequences

    def _preprocess_data(self):
        with mp.Pool(processes=self.num_workers) as pool:
            self.df['canonical_smiles'] = pool.map(canonicalize_smiles, self.df['smiles'])
        self.df = self.df.dropna(subset=['canonical_smiles']).reset_index(drop=True)

        missing_proteins = set(self.df['protein']) - set(self.protein_sequences.keys())
        if missing_proteins:
            print(f"Warning: The following proteins have no sequences found in the FASTA file: {missing_proteins}")
            self.df = self.df[self.df['protein'].isin(self.protein_sequences.keys())].reset_index(drop=True)

    def _precompute_protein_features(self):
        protein_features = {}
        for protein_name, protein_seq in self.protein_sequences.items():
            data = [(protein_name, protein_seq)]
            batch_labels, batch_strs, batch_tokens = self.batch_converter(data)
            batch_tokens = batch_tokens.to(self.device)
            with torch.no_grad():
                results = self.esm_model(batch_tokens, repr_layers=[33], return_contacts=True)
                token_representations = results["representations"][33]
                protein_feature = token_representations.mean(dim=1).squeeze().cpu().numpy()
                protein_features[protein_name] = protein_feature
        torch.cuda.empty_cache()
        return protein_features

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        smiles = row['canonical_smiles']
        protein = row['protein']
        label = row['label']
        protein_feature = self.protein_features[protein]
        return smiles, protein_feature, label


def create_data_loaders(train_csv, fasta_file, tokenizer, esm_model, alphabet, batch_size=64, num_workers=None, device=None):
    num_workers = num_workers or min(mp.cpu_count(), 32)

    print("Creating training set data loader...")
    start_time = time.time()
    train_dataset = ProteinLigandDataset(train_csv, fasta_file, tokenizer, esm_model, alphabet, num_workers=num_workers, device=device)
    end_time = time.time() - start_time
    print(f"times: {end_time:.2f}s")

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

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=num_workers, pin_memory=True)

    print(f"Data loader created: {len(train_dataset)} samples")
    return train_loader
