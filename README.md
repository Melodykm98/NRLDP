# NRLDP — NR Ligand Discovery Platform

A hierarchical computational framework for pan-nuclear receptor (NR) ligand discovery, consisting of three stages:
![alt text](figure1.png)

| Stage | Task | Method |
|-------|------|--------|
| **I** | Pan-NR Ligand Screening | MoLFormer fine-tuning with Res-MLP classifier |
| **II** | Ligand-Target Interaction Prediction | MoLFormer + ESM-2 with bidirectional cross-attention fusion |
| **III** | Target-Specific Ligand Function Discrimination | NRIGN + Reptile meta-learning (few-shot) |

---

## Environment Setup

```bash
pip install -r requirements.txt
```

**Note:** PyTorch should be installed manually to match your CUDA version. The `requirements.txt` provides the core dependencies. See [PyTorch installation guide](https://pytorch.org/get-started/locally/) for details.

---

## Stage I: Pan-NR Ligand Screening

Fine-tune a pretrained MoLFormer model on Dataset I to screen potential NR-binding molecules from large chemical libraries.

### Model Checkpoint

Stage I requires a pretrained MoLFormer checkpoint. You can use the official [MoLFormer-XL](https://huggingface.co/ibm/MoLFormer-XL-both-10pct) release, or pretrain your own via `train_pubchem_light.py`.

Place the checkpoint (`.ckpt`) and its corresponding `hparams.yaml` in a known location.

### Data Format

Input CSV file should contain two columns:

| smiles | labels |
|--------|--------|
| `CC(C)Cc1ccc(Cl)cc1` | 1 |
| `O=C(Nc1ccccc1)c2ccccc2` | 0 |
| `...` | `...` |

- `smiles`: SMILES string of the molecule
- `labels`: binary label (1 = NR binder, 0 = non-binder)

### Usage

```bash
python train_stage1.py \
    --hparams /path/to/hparams.yaml \
    --ckpt /path/to/MoLFormer_checkpoint.ckpt \
    --train_csv ./data/train.csv \
    --epochs 300 \
    --batch_size 512 \
    --lr 1e-3 \
    --save_dir ./model_save/ \
    --save_every 10
```

---

## Stage II: Ligand-Target Interaction Prediction

Fine-tune a MoLFormer + ESM-2 fusion model with bidirectional cross-attention to predict which NR a given ligand binds to.

### Model Checkpoint

Stage II requires the same pretrained MoLFormer checkpoint as Stage I. ESM-2 (`esm2_t33_650M_UR50D`) is downloaded automatically on first use.

### Data Format

Input CSV file should contain three columns:

| smiles | protein | label |
|--------|---------|-------|
| `CC(C)Cc1ccc(Cl)cc1` | `NR1I2` | 1 |
| `O=C(Nc1ccccc1)c2ccccc2` | `NR1I2` | 0 |
| `...` | `...` | `...` |

- `smiles`: SMILES string of the molecule
- `protein`: protein name (must match FASTA header)
- `label`: binary label (1 = known interaction, 0 = no known interaction)

A protein FASTA file is also required (one entry per NR).

### Usage

```bash
python train_stage2.py \
    --hparams /path/to/hparams.yaml \
    --ckpt /path/to/MoLFormer_checkpoint.ckpt \
    --train_csv ./data/train.csv \
    --fasta ./data/proteins.fasta \
    --epochs 200 \
    --batch_size 2048 \
    --lr 1e-3 \
    --save_dir ./model_save/ \
    --save_every 10
```

### Dataset Construction

To construct Dataset II (molecule-protein pairs) from a SMILES-target CSV and a FASTA file:

```bash
python create_dataset.py \
    --smiles_file ./data/smiles_targets.csv \
    --fasta ./data/proteins.fasta \
    --output ./data/complete_dataset_canonical.csv
```

---

## Stage III: Target-Specific Ligand Function Discrimination

Few-shot learning via NRIGN + Reptile meta-learning to discriminate ligand functions (agonist vs antagonist) for specific NR targets.

### Data Format

Input CSV (`label.csv`):

| ligand | label |
|--------|-------|
| `GR_agonist1` | 1 |
| `GR_antagonist1` | 0 |
| `...` | `...` |

- `ligand`: complex key (format: `{NR}_{agonist/antagonist}{N}`)
- `label`: binary label (1 = agonist, 0 = antagonist)

Precomputed graphs (`.pkl` files) for each complex should be placed in a graph directory.

### Usage

```bash
python train_stage3.py \
    --label_csv ./data/label.csv \
    --graph_dir /path/to/complex_graphs/ \
    --graph_ls_path /path/to/graph_ls_cache/ \
    --graph_dic_path /path/to/graph_dic_cache/ \
    --meta_iterations 100000 \
    --meta_lr 1.0 \
    --lr 1e-3 \
    --check_dir ./checkpoint/ \
    --train_result ./train_result/
```