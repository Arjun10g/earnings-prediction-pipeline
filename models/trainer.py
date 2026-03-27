"""
trainer.py
----------
Training loop, early stopping, learning rate warmup + cosine decay,
gradient clipping, and checkpoint management.

Handles one full train/val cycle for a single walk-forward fold.
The tuner calls this repeatedly across folds and hyperparameter trials.
"""

import os
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional
from src.utils.logger import get_logger
from configs.config import MODELS_DIR, SEED
from configs.model_config import load_model_config
from models.architecture import EarningsModel, build_model, save_model_weights
from models.loss import CombinedLoss, compute_class_weights
from models.dataset import EarningsDataset

logger = get_logger(__name__)


# ── Device selection ───────────────────────────────────────────────────────────

def get_device() -> str:
    """
    Returns the best available device.
    Priority: MPS (Apple Silicon) → CUDA → CPU.
    """
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ── LR scheduler ──────────────────────────────────────────────────────────────

class WarmupCosineScheduler:
    """
    Linear warmup followed by cosine decay.

    Warmup: LR increases linearly from 0 → base_lr over warmup_steps.
    Cosine: LR decays from base_lr → min_lr following a cosine curve.

    Transformers are sensitive to LR at initialisation — warmup
    prevents the attention heads from collapsing in early steps
    before gradients are stable.
    """

    def __init__(
        self,
        optimizer    : torch.optim.Optimizer,
        base_lr      : float,
        warmup_steps : int,
        total_steps  : int,
        min_lr       : float = 1e-6,
    ):
        self.optimizer    = optimizer
        self.base_lr      = base_lr
        self.warmup_steps = warmup_steps
        self.total_steps  = total_steps
        self.min_lr       = min_lr
        self.current_step = 0

    def step(self):
        """Updates LR for the current step. Call once per batch."""
        self.current_step += 1
        lr = self._get_lr()
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def _get_lr(self) -> float:
        step = self.current_step

        # Warmup phase
        if step <= self.warmup_steps:
            return self.base_lr * (step / max(self.warmup_steps, 1))

        # Cosine decay phase
        progress = (step - self.warmup_steps) / max(
            self.total_steps - self.warmup_steps, 1
        )
        cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine

    def get_last_lr(self) -> float:
        return self._get_lr()


# ── Early stopping ─────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Monitors validation metric and stops training when no improvement
    is seen for `patience` consecutive epochs.

    Saves the best model weights to disk when improvement is found.
    Restores best weights at the end of training.
    """

    def __init__(
        self,
        patience   : int   = 10,
        min_delta  : float = 1e-4,
        mode       : str   = "min",   # "min" for loss, "max" for IC
        save_path  : str   = None,
    ):
        self.patience   = patience
        self.min_delta  = min_delta
        self.mode       = mode
        self.save_path  = save_path or os.path.join(MODELS_DIR, "best_model.pt")
        self.counter    = 0
        self.best_score = None
        self.stop       = False

    def _is_improvement(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score < self.best_score - self.min_delta
        return score > self.best_score + self.min_delta

    def __call__(
        self,
        score : float,
        model : EarningsModel,
        epoch : int,
        metadata: dict = None,
    ) -> bool:
        """
        Call at end of each epoch with val metric.
        Returns True if training should stop.
        """
        if self._is_improvement(score):
            self.best_score = score
            self.counter    = 0
            save_model_weights(
                model    = model,
                path     = self.save_path,
                metadata = {
                    "epoch"     : epoch,
                    "best_score": score,
                    **(metadata or {}),
                },
            )
            logger.info(
                f"  Early stopping: improvement → "
                f"best={score:.5f} (epoch {epoch})"
            )
        else:
            self.counter += 1
            logger.info(
                f"  Early stopping: no improvement "
                f"{self.counter}/{self.patience}"
            )
            if self.counter >= self.patience:
                self.stop = True
                logger.info("  Early stopping triggered.")

        return self.stop

    def load_best_weights(self, model: EarningsModel, device: str):
        """Restores best weights saved during training."""
        if os.path.exists(self.save_path):
            checkpoint = torch.load(self.save_path, map_location=device, weights_only=True)
            model.load_state_dict(checkpoint["model_state_dict"])
            logger.info(
                f"  Best weights restored — "
                f"score={self.best_score:.5f}"
            )


# ── Metrics ────────────────────────────────────────────────────────────────────

def information_coefficient(
    pred  : np.ndarray,
    actual: np.ndarray,
) -> float:
    """
    Spearman rank correlation between predicted and actual returns.
    Standard metric in quantitative finance for model evaluation.
    IC > 0.05 is generally considered meaningful signal.
    """
    from scipy.stats import spearmanr
    if len(pred) < 3:
        return 0.0
    ic, _ = spearmanr(pred, actual)
    return float(ic) if not np.isnan(ic) else 0.0


def compute_epoch_metrics(
    all_reg_pred : np.ndarray,
    all_reg_true : np.ndarray,
    all_cls_pred : np.ndarray,
    all_cls_true : np.ndarray,
) -> dict:
    """
    Computes all metrics for one epoch.
    Returns a dict suitable for logging.
    """
    ic  = information_coefficient(all_reg_pred, all_reg_true)
    mae = float(np.mean(np.abs(all_reg_pred - all_reg_true)))
    acc = float(np.mean(all_cls_pred == all_cls_true))

    # Per-class accuracy
    metrics = {"ic": ic, "mae": mae, "cls_acc": acc}
    for cls_idx, name in enumerate(["miss", "inline", "beat"]):
        mask = all_cls_true == cls_idx
        if mask.sum() > 0:
            metrics[f"acc_{name}"] = float(
                np.mean(all_cls_pred[mask] == all_cls_true[mask])
            )

    return metrics


# ── Train one epoch ────────────────────────────────────────────────────────────

def train_one_epoch(
    model      : EarningsModel,
    loader     : DataLoader,
    loss_fn    : CombinedLoss,
    optimizer  : torch.optim.AdamW,
    scheduler  : WarmupCosineScheduler,
    device     : str,
    epoch      : int,
    grad_clip  : float = 1.0,
) -> dict:
    """
    Runs one full training epoch.
    Returns dict of training metrics.
    """
    model.train()
    total_loss = total_reg = total_cls = 0.0
    all_reg_pred, all_reg_true = [], []
    all_cls_pred, all_cls_true = [], []

    for batch in loader:
        structured = batch["structured"].to(device)
        nlp        = batch["nlp"].to(device)
        target_reg = batch["target_reg"].to(device)
        target_cls = batch["target_cls"].to(device)
        weights    = batch["weight"].to(device)

        optimizer.zero_grad()

        reg_pred, cls_logits = model(structured, nlp)

        reg_loss, cls_loss, loss = loss_fn(
            reg_pred   = reg_pred,
            cls_logits = cls_logits,
            target_reg = target_reg,
            target_cls = target_cls,
            weights    = weights,
            epoch      = epoch,
        )

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        # Accumulate
        n = len(target_reg)
        total_loss += loss.item()     * n
        total_reg  += reg_loss.item() * n
        total_cls  += cls_loss.item() * n

        all_reg_pred.extend(reg_pred.detach().cpu().numpy())
        all_reg_true.extend(target_reg.cpu().numpy())
        all_cls_pred.extend(
            cls_logits.argmax(dim=-1).cpu().numpy()
        )
        all_cls_true.extend(target_cls.cpu().numpy())

    n_total = len(loader.dataset)
    metrics = compute_epoch_metrics(
        np.array(all_reg_pred), np.array(all_reg_true),
        np.array(all_cls_pred), np.array(all_cls_true),
    )
    metrics.update({
        "loss"    : total_loss / n_total,
        "reg_loss": total_reg  / n_total,
        "cls_loss": total_cls  / n_total,
        "lr"      : scheduler.get_last_lr(),
    })
    return metrics


# ── Validate one epoch ─────────────────────────────────────────────────────────

@torch.no_grad()
def validate_one_epoch(
    model   : EarningsModel,
    loader  : DataLoader,
    loss_fn : CombinedLoss,
    device  : str,
    epoch   : int,
) -> dict:
    """
    Runs one full validation epoch with no gradient computation.
    Returns dict of validation metrics.
    """
    model.eval()
    total_loss = total_reg = total_cls = 0.0
    all_reg_pred, all_reg_true = [], []
    all_cls_pred, all_cls_true = [], []

    for batch in loader:
        structured = batch["structured"].to(device)
        nlp        = batch["nlp"].to(device)
        target_reg = batch["target_reg"].to(device)
        target_cls = batch["target_cls"].to(device)
        weights    = batch["weight"].to(device)

        reg_pred, cls_logits = model(structured, nlp)

        reg_loss, cls_loss, loss = loss_fn(
            reg_pred   = reg_pred,
            cls_logits = cls_logits,
            target_reg = target_reg,
            target_cls = target_cls,
            weights    = weights,
            epoch      = epoch,
        )

        n = len(target_reg)
        total_loss += loss.item()     * n
        total_reg  += reg_loss.item() * n
        total_cls  += cls_loss.item() * n

        all_reg_pred.extend(reg_pred.cpu().numpy())
        all_reg_true.extend(target_reg.cpu().numpy())
        all_cls_pred.extend(
            cls_logits.argmax(dim=-1).cpu().numpy()
        )
        all_cls_true.extend(target_cls.cpu().numpy())

    n_total = len(loader.dataset)
    metrics = compute_epoch_metrics(
        np.array(all_reg_pred), np.array(all_reg_true),
        np.array(all_cls_pred), np.array(all_cls_true),
    )
    metrics.update({
        "loss"    : total_loss / n_total,
        "reg_loss": total_reg  / n_total,
        "cls_loss": total_cls  / n_total,
    })
    return metrics


# ── Full training run ──────────────────────────────────────────────────────────

def train(
    model      : EarningsModel,
    train_ds   : EarningsDataset,
    val_ds     : EarningsDataset,
    config     : dict,
    device     : str          = None,
    fold       : int          = 0,
    trial_id   : int          = None,
    save_path  : str          = None,
) -> dict:
    """
    Full training run for one walk-forward fold.

    Args:
        model     : initialised EarningsModel
        train_ds  : training EarningsDataset
        val_ds    : validation EarningsDataset
        config    : hyperparameter config dict
        device    : compute device (auto-detected if None)
        fold      : fold index for logging + checkpoint naming
        trial_id  : Optuna trial id if called from tuner
        save_path : where to save best model weights

    Returns:
        dict with best val metrics across all epochs
    """
    if device is None:
        device = get_device()

    # ── Config ────────────────────────────────────────────────────────────────
    lr           = config.get("learning_rate",      1e-4)
    batch_size   = config.get("batch_size",           64)
    max_epochs   = config.get("max_epochs",          100)
    patience     = config.get("early_stop_patience",  10)
    warmup_steps = config.get("lr_warmup_steps",     500)
    weight_decay = config.get("weight_decay",        1e-4)
    grad_clip    = 1.0

    # ── DataLoaders ───────────────────────────────────────────────────────────
    train_loader = DataLoader(
        train_ds,
        batch_size = batch_size,
        shuffle    = True,
        num_workers= 0,
        pin_memory = device == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size = batch_size * 2,
        shuffle    = False,
        num_workers= 0,
    )

    # ── Class weights ──────────────────────────────────────────────────────────
    class_weights = compute_class_weights(
        train_ds.target_cls, device=device
    )

    # ── Loss ──────────────────────────────────────────────────────────────────
    loss_fn = CombinedLoss(class_weights=class_weights).to(device)

    # ── Optimiser ─────────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(loss_fn.parameters()),
        lr           = lr,
        weight_decay = weight_decay,
    )

    # ── LR Scheduler ──────────────────────────────────────────────────────────
    total_steps = max_epochs * len(train_loader)
    scheduler   = WarmupCosineScheduler(
        optimizer    = optimizer,
        base_lr      = lr,
        warmup_steps = warmup_steps,
        total_steps  = total_steps,
    )

    # ── Early stopping ─────────────────────────────────────────────────────────
    ckpt_name   = f"fold{fold}" + (f"_trial{trial_id}" if trial_id else "") + ".pt"
    ckpt_path   = save_path or os.path.join(MODELS_DIR, ckpt_name)
    early_stop  = EarlyStopping(
        patience  = patience,
        mode      = "max",       # maximise IC
        save_path = ckpt_path,
    )

    model.to(device)

    # ── Training loop ──────────────────────────────────────────────────────────
    best_metrics = {}

    logger.info(
        f"Training fold {fold} — "
        f"device={device}, lr={lr}, batch={batch_size}, "
        f"epochs={max_epochs}, warmup={warmup_steps}"
    )

    for epoch in range(max_epochs):
        train_metrics = train_one_epoch(
            model, train_loader, loss_fn,
            optimizer, scheduler, device, epoch, grad_clip,
        )
        val_metrics = validate_one_epoch(
            model, val_loader, loss_fn, device, epoch,
        )

        # Log
        logger.info(
            f"  Epoch {epoch+1:03d}/{max_epochs} | "
            f"train loss={train_metrics['loss']:.4f} "
            f"ic={train_metrics['ic']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} "
            f"ic={val_metrics['ic']:.4f} "
            f"acc={val_metrics['cls_acc']:.4f} | "
            f"lr={train_metrics['lr']:.2e} "
            f"alpha={loss_fn.scheduler.get_alpha(epoch):.2f}"
        )

        # Early stopping on val IC
        should_stop = early_stop(
            score    = val_metrics["ic"],
            model    = model,
            epoch    = epoch + 1,
            metadata = {
                "train_metrics": train_metrics,
                "val_metrics"  : val_metrics,
                "config"       : config,
            },
        )

        if early_stop.best_score == val_metrics["ic"]:
            best_metrics = {
                f"val_{k}": v
                for k, v in val_metrics.items()
            }
            best_metrics["best_epoch"] = epoch + 1

        if should_stop:
            break

    # Restore best weights
    early_stop.load_best_weights(model, device)
    logger.info(
        f"Fold {fold} complete — "
        f"best val IC={early_stop.best_score:.5f} "
        f"at epoch {best_metrics.get('best_epoch', '?')}"
    )

    return best_metrics


# ── Convenience: train from master DataFrame ───────────────────────────────────

def train_fold(
    df          : "pd.DataFrame",
    train_idx   : "pd.Index",
    val_idx     : "pd.Index",
    config      : dict = None,
    device      : str  = None,
    fold        : int  = 0,
    trial_id    : int  = None,
) -> tuple[EarningsModel, dict]:
    """
    Builds dataset, model, and runs training for one fold.
    Convenience wrapper used by the tuner and standalone training.

    Returns (trained_model, best_val_metrics).
    """
    from models.dataset import build_datasets

    if config is None:
        config = load_model_config()

    if device is None:
        device = get_device()

    train_ds, val_ds, _, scaler, structured_cols, nlp_cols = build_datasets(
        df        = df,
        train_idx = train_idx,
        val_idx   = val_idx,
    )

    model = build_model(
        n_structured = len(structured_cols),
        n_nlp        = len(nlp_cols),
        config       = config,
        device       = device,
    )

    best_metrics = train(
        model    = model,
        train_ds = train_ds,
        val_ds   = val_ds,
        config   = config,
        device   = device,
        fold     = fold,
        trial_id = trial_id,
    )

    return model, best_metrics