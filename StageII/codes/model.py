import torch
import torch.nn as nn
from train_pubchem_light import LightningModule
from fast_transformers.masking import LengthMask as LM


class MolFormerFeatureExtractor(nn.Module):
    """MoLFormer feature extractor with fixed-length sequence support."""
    def __init__(self, lm_model, fixed_length=150):
        super().__init__()
        self.lm = lm_model
        self.fixed_length = fixed_length

    def forward(self, input_ids, attention_mask):
        batch_size = input_ids.size(0)
        seq_lengths = torch.full((batch_size,), self.fixed_length,
                                 dtype=torch.long, device=input_ids.device)
        length_mask = LM(seq_lengths)

        token_embeddings = self.lm.blocks(
            self.lm.tok_emb(input_ids),
            length_mask=length_mask
        )

        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        embeddings = torch.sum(token_embeddings * mask_expanded, 1) / torch.clamp(mask_expanded.sum(1), min=1e-9)
        return embeddings


class BidirectionalCrossAttentionFusion(nn.Module):
    """Bidirectional cross-attention fusion for molecule-protein features."""
    def __init__(self, mol_dim, protein_dim, hidden_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.mol_proj = nn.Linear(mol_dim, hidden_dim)
        self.protein_proj = nn.Linear(protein_dim, hidden_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        self.norm_mol = nn.LayerNorm(hidden_dim)
        self.norm_protein = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, mol_features, protein_features):
        mol_proj = self.mol_proj(mol_features)
        protein_proj = self.protein_proj(protein_features)

        mol_seq = mol_proj.unsqueeze(0)
        protein_seq = protein_proj.unsqueeze(0)

        mol_attn, _ = self.cross_attn(query=mol_seq, key=protein_seq, value=protein_seq)
        mol_attn = mol_attn.squeeze(0)
        mol_output = self.norm_mol(mol_attn + mol_proj)
        mol_output = self.dropout(mol_output)

        protein_attn, _ = self.cross_attn(query=protein_seq, key=mol_seq, value=mol_seq)
        protein_attn = protein_attn.squeeze(0)
        protein_output = self.norm_protein(protein_attn + protein_proj)
        protein_output = self.dropout(protein_output)

        combined = torch.cat([mol_output, protein_output], dim=1)
        return combined


class FusionClassifier(nn.Module):
    """Fusion classifier with selectable fusion method."""
    def __init__(self, mol_dim, protein_dim, hidden_dim, num_heads=8, num_classes=2,
                 fusion_method='bidirectional', dropout=0.1):
        super().__init__()
        self.fusion_method = fusion_method

        self.fusion = BidirectionalCrossAttentionFusion(mol_dim, protein_dim, hidden_dim, num_heads, dropout)
        classifier_input_dim = hidden_dim * 2

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, mol_features, protein_features):
        fused_features = self.fusion(mol_features, protein_features)
        output = self.classifier(fused_features)
        return output


class CombinedModel(nn.Module):
    """Complete model combining molecular and protein feature extraction."""
    def __init__(self, mol_extractor, classifier):
        super().__init__()
        self.mol_extractor = mol_extractor
        self.classifier = classifier

    def forward(self, input_ids, attention_mask, protein_features):
        mol_features = self.mol_extractor(input_ids, attention_mask)
        outputs = self.classifier(mol_features, protein_features)
        return outputs
