"""
architecture.py
---------------
Neural network architecture for earnings prediction.

Two-branch design:
  Structured branch  — FT-Transformer (Feature Tokenizer + Transformer)
                       Each financial feature gets its own embedding vector.
                       Self-attention learns which features matter given
                       the others — handles correlated features natively.

  NLP branch         — Small dense block compressing the NLP feature vector
                       (32-dim PCA embedding + ~35 explicit features).

  Fusion layer       — Cross-attention between structured and NLP branches
                       followed by two dense layers.

  Output heads       — Regression head (5-day return) +
                       Classifier head (beat / in-line / miss)
                       trained jointly via combined loss.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── Feature tokenizer ──────────────────────────────────────────────────────────

class FeatureTokenizer(nn.Module):
    """
    Projects each scalar feature into its own embedding vector.
    This is the key difference from a standard MLP — instead of
    concatenating raw features and passing through a dense layer,
    each feature gets an independent embedding that the transformer
    can then attend over.

    Input : (batch, n_features) float tensor
    Output: (batch, n_features, embed_dim) tensor
    """

    def __init__(self, n_features: int, embed_dim: int):
        super().__init__()
        self.n_features = n_features
        self.embed_dim  = embed_dim

        # One linear projection per feature — weight matrix W is
        # (n_features, embed_dim), bias is (n_features, embed_dim)
        self.weight = nn.Parameter(
            torch.empty(n_features, embed_dim)
        )
        self.bias   = nn.Parameter(
            torch.zeros(n_features, embed_dim)
        )
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_features)
        # weight: (n_features, embed_dim)
        # out: (batch, n_features, embed_dim)
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


# ── Transformer block ──────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    Single transformer encoder block with:
      - Multi-head self-attention
      - Pre-norm (LayerNorm before attention — more stable than post-norm)
      - Feed-forward network with GELU activation
      - Residual connections
      - Dropout

    Pre-norm is preferred for financial tabular data because
    post-norm can cause training instability when feature
    scales vary widely.
    """

    def __init__(
        self,
        embed_dim  : int,
        n_heads    : int,
        ffn_mult   : int   = 4,
        dropout    : float = 0.1,
    ):
        super().__init__()

        self.norm1    = nn.LayerNorm(embed_dim)
        self.attn     = nn.MultiheadAttention(
            embed_dim   = embed_dim,
            num_heads   = n_heads,
            dropout     = dropout,
            batch_first = True,
        )
        self.norm2    = nn.LayerNorm(embed_dim)
        self.ffn      = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * ffn_mult, embed_dim),
        )
        self.dropout  = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_tokens, embed_dim)

        # Self-attention with pre-norm and residual
        residual = x
        x        = self.norm1(x)
        x, _     = self.attn(x, x, x)
        x        = self.dropout(x)
        x        = x + residual

        # FFN with pre-norm and residual
        residual = x
        x        = self.norm2(x)
        x        = self.ffn(x)
        x        = self.dropout(x)
        x        = x + residual

        return x


# ── FT-Transformer structured branch ──────────────────────────────────────────

class StructuredBranch(nn.Module):
    """
    Feature Tokenizer + Transformer (FT-Transformer) for structured features.

    Pipeline:
      1. FeatureTokenizer  → (batch, n_features, embed_dim)
      2. N TransformerBlocks with self-attention
      3. Mean pool across feature tokens → (batch, embed_dim)

    The mean pool at the end produces a fixed-size representation
    regardless of how many features are present.
    """

    def __init__(
        self,
        n_features  : int,
        embed_dim   : int,
        n_layers    : int,
        n_heads     : int,
        ffn_mult    : int   = 4,
        dropout     : float = 0.1,
    ):
        super().__init__()

        self.tokenizer   = FeatureTokenizer(n_features, embed_dim)
        self.transformer = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads, ffn_mult, dropout)
            for _ in range(n_layers)
        ])
        self.norm        = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_features)
        tokens = self.tokenizer(x)           # (batch, n_features, embed_dim)
        for block in self.transformer:
            tokens = block(tokens)           # (batch, n_features, embed_dim)
        tokens = self.norm(tokens)
        return tokens.mean(dim=1)            # (batch, embed_dim)


# ── NLP dense branch ───────────────────────────────────────────────────────────

class NLPBranch(nn.Module):
    """
    Small dense block that compresses the NLP feature vector.
    The NLP features are already lower-dimensional (PCA + explicit)
    so a full transformer is overkill — two dense layers suffice.

    Uses GELU activation, LayerNorm, and dropout for consistency
    with the structured branch.
    """

    def __init__(
        self,
        n_nlp_features: int,
        hidden_dim    : int,
        dropout       : float = 0.1,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_nlp_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_dim = hidden_dim // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Cross-attention fusion ─────────────────────────────────────────────────────

class CrossAttentionFusion(nn.Module):
    """
    Single cross-attention layer fusing structured and NLP branches.

    The NLP embedding queries the structured embedding — asking
    "which financial features are most relevant given what
    management is saying?"

    This is more expressive than simple concatenation because it
    lets the model arbitrate conflicts between fundamentals and
    management tone before the final prediction.

    After cross-attention, both representations are concatenated
    and passed through two dense layers.
    """

    def __init__(
        self,
        structured_dim: int,
        nlp_dim       : int,
        fusion_dim    : int,
        n_heads       : int = 4,
        dropout       : float = 0.1,
    ):
        super().__init__()

        # Project both branches to common fusion_dim before attention
        self.proj_structured = nn.Linear(structured_dim, fusion_dim)
        self.proj_nlp        = nn.Linear(nlp_dim,        fusion_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim   = fusion_dim,
            num_heads   = n_heads,
            dropout     = dropout,
            batch_first = True,
        )

        self.norm_s  = nn.LayerNorm(fusion_dim)
        self.norm_n  = nn.LayerNorm(fusion_dim)
        self.dropout = nn.Dropout(dropout)

        # Post-fusion dense layers
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.LayerNorm(fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_dim = fusion_dim // 2

    def forward(
        self,
        structured: torch.Tensor,
        nlp       : torch.Tensor,
    ) -> torch.Tensor:
        # structured: (batch, structured_dim)
        # nlp:        (batch, nlp_dim)

        # Project to common dim and add sequence dimension for attention
        s_proj = self.proj_structured(structured)           # (batch, fusion_dim)
        n_proj_full = self.proj_nlp(nlp)                    # (batch, fusion_dim)
        s = s_proj.unsqueeze(1)                             # (batch, 1, fusion_dim)
        n = n_proj_full.unsqueeze(1)                        # (batch, 1, fusion_dim)

        # NLP queries structured — "what financials matter given this tone?"
        s_attended, _ = self.cross_attn(
            query = n,   # NLP queries
            key   = s,   # structured keys
            value = s,   # structured values
        )
        s_attended = self.dropout(s_attended).squeeze(1)   # (batch, fusion_dim)
        n_proj     = n_proj_full                            # (batch, fusion_dim)

        # Residual norm — reuse already-computed s_proj (no double forward pass)
        s_attended = self.norm_s(s_attended + s_proj)
        n_proj     = self.norm_n(n_proj)

        # Concatenate and pass through fusion MLP
        fused = torch.cat([s_attended, n_proj], dim=-1)    # (batch, fusion_dim * 2)
        return self.fusion_mlp(fused)                      # (batch, fusion_dim // 2)


# ── Output heads ───────────────────────────────────────────────────────────────

class RegressionHead(nn.Module):
    """
    Predicts 5-day forward return (continuous).
    Single linear output — no activation, unbounded.
    """

    def __init__(self, in_dim: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.GELU(),
            nn.Linear(in_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x).squeeze(-1)   # (batch,)


class ClassifierHead(nn.Module):
    """
    Predicts beat / in-line / miss (3-class ordinal classification).
    Output is raw logits — softmax applied in loss function.
    """

    def __init__(self, in_dim: int, n_classes: int = 3):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.GELU(),
            nn.Linear(in_dim // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)   # (batch, n_classes)


# ── Full model ─────────────────────────────────────────────────────────────────

class EarningsModel(nn.Module):
    """
    Full two-branch earnings prediction model.

    Forward pass returns (reg_pred, cls_logits):
      reg_pred   : (batch,)       — predicted 5-day return
      cls_logits : (batch, 3)     — beat/in-line/miss logits

    Args:
        n_structured    : number of structured input features
        n_nlp           : number of NLP input features
        embed_dim       : token embedding dimension (FT-Transformer)
        n_layers        : number of transformer layers
        n_heads         : number of attention heads
        ffn_mult        : FFN hidden = embed_dim * ffn_mult
        fusion_dim      : cross-attention and fusion MLP dimension
        dropout_transformer : dropout in transformer blocks
        dropout_fusion      : dropout in fusion MLP and output heads
    """

    def __init__(
        self,
        n_structured       : int,
        n_nlp              : int,
        embed_dim          : int   = 128,
        n_layers           : int   = 4,
        n_heads            : int   = 6,
        ffn_mult           : int   = 4,
        fusion_dim         : int   = 256,
        dropout_transformer: float = 0.3,
        dropout_fusion     : float = 0.2,
        n_classes          : int   = 3,
    ):
        super().__init__()

        # Validate attention heads
        if embed_dim % n_heads != 0:
            # Find the nearest valid n_heads
            for h in [n_heads, n_heads - 1, n_heads + 1, 4, 2, 1]:
                if embed_dim % h == 0:
                    logger.warning(
                        f"embed_dim {embed_dim} not divisible by n_heads "
                        f"{n_heads} — using {h} heads instead."
                    )
                    n_heads = h
                    break

        if fusion_dim % 4 != 0:
            fusion_dim = (fusion_dim // 4) * 4
            logger.warning(f"fusion_dim adjusted to {fusion_dim} (must be divisible by 4).")

        self.n_structured = n_structured
        self.n_nlp        = n_nlp

        # ── Branches ──────────────────────────────────────────────────────────
        self.structured_branch = StructuredBranch(
            n_features = n_structured,
            embed_dim  = embed_dim,
            n_layers   = n_layers,
            n_heads    = n_heads,
            ffn_mult   = ffn_mult,
            dropout    = dropout_transformer,
        )

        nlp_hidden = max(64, n_nlp * 2)
        self.nlp_branch = NLPBranch(
            n_nlp_features = n_nlp,
            hidden_dim     = nlp_hidden,
            dropout        = dropout_fusion,
        )

        # ── Fusion ────────────────────────────────────────────────────────────
        self.fusion = CrossAttentionFusion(
            structured_dim = embed_dim,
            nlp_dim        = self.nlp_branch.out_dim,
            fusion_dim     = fusion_dim,
            n_heads        = min(4, fusion_dim // 32),
            dropout        = dropout_fusion,
        )

        # ── Output heads ──────────────────────────────────────────────────────
        self.reg_head = RegressionHead(self.fusion.out_dim)
        self.cls_head = ClassifierHead(self.fusion.out_dim, n_classes)

        # Log model size
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            f"EarningsModel initialised — "
            f"{n_structured} structured, {n_nlp} NLP features | "
            f"{n_params:,} trainable parameters."
        )

    def forward(
        self,
        structured: torch.Tensor,
        nlp       : torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            structured : (batch, n_structured)
            nlp        : (batch, n_nlp)

        Returns:
            reg_pred   : (batch,)    — predicted return
            cls_logits : (batch, 3)  — beat/in-line/miss logits
        """
        s_embed  = self.structured_branch(structured)  # (batch, embed_dim)
        n_embed  = self.nlp_branch(nlp)                # (batch, nlp_out_dim)
        fused    = self.fusion(s_embed, n_embed)       # (batch, fusion_out_dim)

        reg_pred   = self.reg_head(fused)              # (batch,)
        cls_logits = self.cls_head(fused)              # (batch, 3)

        return reg_pred, cls_logits


# ── Model factory ──────────────────────────────────────────────────────────────

def build_model(
    n_structured: int,
    n_nlp       : int,
    config      : dict,
    device      : str = "cpu",
) -> EarningsModel:
    """
    Builds and returns an EarningsModel from a config dict.
    Config dict keys match model __init__ args.
    Moves model to device.

    Usage:
        from configs.model_config import load_model_config
        config = load_model_config()
        model  = build_model(n_structured, n_nlp, config, device="mps")
    """
    model = EarningsModel(
        n_structured        = n_structured,
        n_nlp               = n_nlp,
        embed_dim           = config.get("embed_dim",            128),
        n_layers            = config.get("n_transformer_layers",   4),
        n_heads             = config.get("n_attention_heads",       6),
        ffn_mult            = config.get("ffn_dim_multiplier",      4),
        fusion_dim          = config.get("fusion_hidden_dim",     256),
        dropout_transformer = config.get("dropout_transformer",   0.3),
        dropout_fusion      = config.get("dropout_fusion",        0.2),
    ).to(device)

    return model


def load_model_weights(
    model    : EarningsModel,
    path     : str,
    device   : str = "cpu",
) -> EarningsModel:
    """
    Loads saved model weights from a .pt checkpoint file.
    Safe to call with map_location for cross-device loading
    (e.g. trained on MPS, loading on CPU for inference).
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info(f"Model weights loaded from {path}")
    return model


def save_model_weights(
    model    : EarningsModel,
    path     : str,
    metadata : dict = None,
):
    """
    Saves model weights and optional metadata to a .pt file.
    metadata can include val_ic, epoch, config etc.
    """
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "metadata"        : metadata or {},
    }
    torch.save(checkpoint, path)
    logger.info(f"Model weights saved to {path}")