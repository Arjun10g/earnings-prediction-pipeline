"""
loss.py
-------
Combined loss function for joint regression + classification training.

Three components:
  1. Huber loss          — regression head (5-day return)
                           Robust to earnings surprise outliers.
                           Acts like MSE for small errors, MAE for large.

  2. Ordinal cross-entropy — classifier head (beat / in-line / miss)
                             Treats classes as ordered (miss < in-line < beat)
                             not independent. A miss predicted as beat is
                             penalised more than a miss predicted as in-line.

  3. Combined loss       — α * huber + (1-α) * ordinal_ce
                           α anneals from 0.5 → 0.7 over warmup epochs
                           so the classifier stabilises direction first
                           before the regression head takes over.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils.logger import get_logger
from configs.config import (
    LOSS_ALPHA_FINAL,
    LOSS_ALPHA_WARMUP,
    LOSS_ALPHA_WARMUP_EPOCHS,
)

logger = get_logger(__name__)


# ── Huber loss ─────────────────────────────────────────────────────────────────

class HuberLoss(nn.Module):
    """
    Huber loss for regression head.

    delta controls the boundary between MSE and MAE behaviour:
      |error| <= delta  →  0.5 * error^2          (MSE regime)
      |error| >  delta  →  delta * (|error| - 0.5 * delta)  (MAE regime)

    delta=1.0 is the standard default. For financial returns where
    outliers are common (earnings surprises, macro events), this is
    more appropriate than pure MSE which would over-penalise large
    moves and push the model toward predicting the mean.

    Supports per-sample weights for class-imbalance correction.
    """

    def __init__(self, delta: float = 1.0):
        super().__init__()
        self.delta = delta

    def forward(
        self,
        pred   : torch.Tensor,    # (batch,) predicted returns
        target : torch.Tensor,    # (batch,) actual returns
        weights: torch.Tensor = None,  # (batch,) optional sample weights
    ) -> torch.Tensor:

        loss = F.huber_loss(pred, target, delta=self.delta, reduction="none")

        if weights is not None:
            loss = loss * weights

        return loss.mean()


# ── Ordinal cross-entropy ──────────────────────────────────────────────────────

class OrdinalCrossEntropyLoss(nn.Module):
    """
    Ordinal cross-entropy for the classifier head.

    Standard cross-entropy treats miss/in-line/beat as independent
    categories — predicting miss when the answer is beat is penalised
    the same as predicting in-line when the answer is beat.

    Ordinal CE encodes the ordering (miss=0 < in-line=1 < beat=2)
    by decomposing the prediction into binary thresholds:
      P(y > 0) — probability of at least in-line
      P(y > 1) — probability of beat

    This means:
      - A miss predicted as beat incurs TWO binary losses
      - A miss predicted as in-line incurs ONE binary loss
      - A miss predicted as miss incurs ZERO binary loss

    Implementation follows the Coral ordinal regression framework
    (Cao et al. 2019) adapted for 3 classes.

    Also supports standard cross-entropy as a fallback via
    use_ordinal=False — useful for ablation studies.
    """

    def __init__(
        self,
        n_classes   : int   = 3,
        class_weights: torch.Tensor = None,
        use_ordinal : bool  = True,
    ):
        super().__init__()
        self.n_classes    = n_classes
        self.use_ordinal  = use_ordinal
        self.n_thresholds = n_classes - 1   # 2 binary thresholds for 3 classes

        # Learnable bias terms for each threshold
        # Initialised to zero — model learns the offset
        self.bias = nn.Parameter(torch.zeros(self.n_thresholds))

        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

    def _ordinal_loss(
        self,
        logits  : torch.Tensor,   # (batch, n_classes)
        targets : torch.Tensor,   # (batch,) int labels 0/1/2
        weights : torch.Tensor,   # (batch,) sample weights
    ) -> torch.Tensor:
        """
        Computes ordinal cross-entropy via binary threshold decomposition.

        For each sample with label y:
          - Construct binary target vector of length n_thresholds
          - t[k] = 1 if y > k else 0
          - e.g. y=2 (beat)    → [1, 1]
          - e.g. y=1 (in-line) → [1, 0]
          - e.g. y=0 (miss)    → [0, 0]

        Each threshold gets a binary cross-entropy loss.
        """
        batch = logits.shape[0]

        # Use mean of logits across classes as the cumulative signal
        # then apply per-threshold bias
        cumulative = logits.mean(dim=-1, keepdim=True)     # (batch, 1)
        thresholds = cumulative + self.bias.unsqueeze(0)   # (batch, n_thresholds)

        # Build binary target matrix
        # targets: (batch,) → expand to (batch, n_thresholds)
        ordinal_targets = torch.zeros(
            batch, self.n_thresholds,
            dtype=torch.float32,
            device=logits.device,
        )
        for k in range(self.n_thresholds):
            ordinal_targets[:, k] = (targets > k).float()

        # Binary cross-entropy per threshold
        bce_loss = F.binary_cross_entropy_with_logits(
            thresholds,
            ordinal_targets,
            reduction="none",
        )   # (batch, n_thresholds)

        # Average across thresholds, then weight by sample weights
        per_sample = bce_loss.mean(dim=-1)   # (batch,)
        per_sample = per_sample * weights

        return per_sample.mean()

    def _standard_loss(
        self,
        logits  : torch.Tensor,
        targets : torch.Tensor,
        weights : torch.Tensor,
    ) -> torch.Tensor:
        """Standard weighted cross-entropy fallback."""
        loss = F.cross_entropy(
            logits,
            targets,
            weight    = self.class_weights,
            reduction = "none",
        )
        return (loss * weights).mean()

    def forward(
        self,
        logits  : torch.Tensor,         # (batch, n_classes)
        targets : torch.Tensor,         # (batch,) int labels
        weights : torch.Tensor = None,  # (batch,) sample weights
    ) -> torch.Tensor:

        if weights is None:
            weights = torch.ones(
                logits.shape[0],
                dtype  = torch.float32,
                device = logits.device,
            )

        if self.use_ordinal:
            return self._ordinal_loss(logits, targets, weights)
        else:
            return self._standard_loss(logits, targets, weights)


# ── Alpha scheduler ────────────────────────────────────────────────────────────

class AlphaScheduler:
    """
    Linearly anneals the regression/classification loss weighting alpha
    from LOSS_ALPHA_WARMUP → LOSS_ALPHA_FINAL over warmup epochs.

    Rationale:
      Early training — equal weighting (α=0.5) lets the classifier
      stabilise direction (beat vs miss) before the regression head
      tries to predict exact magnitude.

      After warmup — shift toward regression (α=0.7) since return
      prediction is the primary objective.

    Usage:
        scheduler = AlphaScheduler()
        for epoch in range(max_epochs):
            alpha = scheduler.get_alpha(epoch)
            loss  = alpha * reg_loss + (1 - alpha) * cls_loss
    """

    def __init__(
        self,
        alpha_start : float = LOSS_ALPHA_WARMUP,
        alpha_final : float = LOSS_ALPHA_FINAL,
        warmup_epochs: int  = LOSS_ALPHA_WARMUP_EPOCHS,
    ):
        self.alpha_start   = alpha_start
        self.alpha_final   = alpha_final
        self.warmup_epochs = warmup_epochs

    def get_alpha(self, epoch: int) -> float:
        """
        Returns alpha for the given epoch.
        Linear interpolation during warmup, constant after.
        """
        if self.warmup_epochs <= 0:
            return self.alpha_final

        progress = min(epoch / self.warmup_epochs, 1.0)
        alpha    = (
            self.alpha_start +
            (self.alpha_final - self.alpha_start) * progress
        )
        return round(alpha, 4)


# ── Combined loss ──────────────────────────────────────────────────────────────

class CombinedLoss(nn.Module):
    """
    Joint regression + classification loss.

    total_loss = α * huber_loss + (1 - α) * ordinal_ce_loss

    α anneals from 0.5 → 0.7 over warmup epochs via AlphaScheduler.

    Class weights for the ordinal head are computed from the training
    set label distribution — passed in at construction time.

    Usage:
        loss_fn   = CombinedLoss(class_weights=weights_tensor)
        reg_loss, cls_loss, total = loss_fn(
            reg_pred, cls_logits, target_reg, target_cls,
            weights=sample_weights, epoch=current_epoch
        )
    """

    def __init__(
        self,
        class_weights : torch.Tensor = None,
        huber_delta   : float        = 1.0,
        use_ordinal   : bool         = True,
    ):
        super().__init__()

        self.huber     = HuberLoss(delta=huber_delta)
        self.ordinal   = OrdinalCrossEntropyLoss(
            n_classes    = 3,
            class_weights= class_weights,
            use_ordinal  = use_ordinal,
        )
        self.scheduler = AlphaScheduler()

    def forward(
        self,
        reg_pred    : torch.Tensor,         # (batch,)
        cls_logits  : torch.Tensor,         # (batch, 3)
        target_reg  : torch.Tensor,         # (batch,)
        target_cls  : torch.Tensor,         # (batch,) int
        weights     : torch.Tensor = None,  # (batch,) sample weights
        epoch       : int          = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            reg_loss   : Huber loss scalar
            cls_loss   : Ordinal CE scalar
            total_loss : Combined weighted scalar
        """
        if weights is None:
            weights = torch.ones(
                reg_pred.shape[0],
                dtype  = torch.float32,
                device = reg_pred.device,
            )

        reg_loss   = self.huber(reg_pred,   target_reg, weights)
        cls_loss   = self.ordinal(cls_logits, target_cls, weights)

        alpha      = self.scheduler.get_alpha(epoch)
        total_loss = alpha * reg_loss + (1.0 - alpha) * cls_loss

        return reg_loss, cls_loss, total_loss


# ── Class weight computation ───────────────────────────────────────────────────

def compute_class_weights(
    labels : torch.Tensor,
    n_classes: int = 3,
    device : str = "cpu",
) -> torch.Tensor:
    """
    Computes inverse-frequency class weights from training labels.
    Recomputed at each walk-forward fold since class distribution
    can shift across time periods.

    Returns a (n_classes,) float tensor.

    Usage:
        weights = compute_class_weights(train_labels, device=device)
        loss_fn = CombinedLoss(class_weights=weights)
    """
    counts  = torch.bincount(labels.long(), minlength=n_classes).float()
    counts  = counts.clamp(min=1)    # avoid division by zero
    weights = 1.0 / counts
    weights = weights / weights.sum() * n_classes   # normalise to sum to n_classes
    logger.info(
        f"Class weights — "
        f"miss: {weights[0]:.3f}, "
        f"in-line: {weights[1]:.3f}, "
        f"beat: {weights[2]:.3f}"
    )
    return weights.to(device)