import pandas as pd
import numpy as np
from Bio import SeqIO
from collections import defaultdict
import multiprocessing as mp
from rdkit import Chem
import argparse
import os


class SimpleDatasetCreator:
    def __init__(self, smiles_file, fasta_file):
        self.smiles_data = pd.read_csv(smiles_file)
        self.protein_sequences = self._load_fasta(fasta_file)
        self.all_proteins = list(self.protein_sequences.keys())
        print(f"Available proteins: {len(self.all_proteins)}")

    def _load_fasta(self, fasta_file):
        protein_sequences = {}
        for record in SeqIO.parse(fasta_file, "fasta"):
            protein_sequences[record.id] = str(record.seq)
        print(f"Loaded {len(protein_sequences)} protein sequences")
        return protein_sequences

    def create_complete_dataset(self):
        print("=== Creating Complete Dataset ===")
        molecule_targets = defaultdict(set)
        for idx, row in self.smiles_data.iterrows():
            smiles = row['smiles']
            target = row['target']
            if target in self.protein_sequences:
                molecule_targets[smiles].add(target)

        all_pairs = []
        for smiles, known_targets in molecule_targets.items():
            for protein in self.all_proteins:
                label = 1 if protein in known_targets else 0
                all_pairs.append({
                    'smiles': smiles,
                    'protein': protein,
                    'label': label
                })

        df = pd.DataFrame(all_pairs)
        self._print_statistics(df, molecule_targets)
        return df

    def _print_statistics(self, df, molecule_targets):
        total_pairs = len(df)
        positive_pairs = len(df[df['label'] == 1])
        negative_pairs = len(df[df['label'] == 0])
        print(f"\n=== Dataset Statistics ===")
        print(f"Total molecule-protein pairs: {total_pairs:,}")
        print(f"Positive pairs (known interactions): {positive_pairs:,}")
        print(f"Negative pairs: {negative_pairs:,}")
        print(f"Positive-Negative ratio: 1:{negative_pairs / positive_pairs:.2f}")


def canonicalize_smiles(smiles):
    try:
        return Chem.MolToSmiles(Chem.MolFromSmiles(smiles), canonical=True, isomericSmiles=True)
    except:
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Stage II: Dataset II Construction')
    parser.add_argument('--smiles_file', type=str, required=True,
                        help='CSV file with SMILES and target columns')
    parser.add_argument('--fasta', type=str, required=True,
                        help='FASTA file with protein sequences')
    parser.add_argument('--output', type=str, default='./data/complete_dataset_canonical.csv',
                        help='Output CSV file path')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Number of workers for parallel processing (0 = auto)')
    args = parser.parse_args()

    creator = SimpleDatasetCreator(
        smiles_file=args.smiles_file,
        fasta_file=args.fasta
    )

    complete_df = creator.create_complete_dataset()

    num_workers = args.num_workers or min(mp.cpu_count(), 32)
    print(f"Using {num_workers} workers for parallel processing...")

    with mp.Pool(processes=num_workers) as pool:
        complete_df['canonical_smiles'] = pool.map(canonicalize_smiles, complete_df['smiles'])

    con_df = complete_df.dropna(subset=['canonical_smiles']).reset_index(drop=True)
    con_df['smiles'] = con_df['canonical_smiles']
    con_df = con_df.drop('canonical_smiles', axis=1)

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    con_df.to_csv(args.output, index=False)
    print(f"Saved to: {args.output}")
