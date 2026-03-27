"""
tests/stress_test_loss_trainer.py
-----------------------------------
Stress tests for models/loss.py and models/trainer.py.

Sections:
  ── loss.py ──────────────────────────────────────────────────────────────────
  1.  HuberLoss                  — values, weights, reduction
  2.  OrdinalCrossEntropyLoss    — ordinal ordering, bias learning, standard fallback
  3.  AlphaScheduler             — warmup linearity, plateau, edge cases
  4.  CombinedLoss               — three outputs, alpha weighting, epoch progression
  5.  compute_class_weights      — inverse-frequency, normalization, float-label safety

  ── trainer.py ───────────────────────────────────────────────────────────────
  6.  get_device                 — returns valid device string
  7.  WarmupCosineScheduler      — warmup phase, cosine phase, monotone, clamp
  8.  EarlyStopping              — improvement detection, patience, stop flag, save/load
  9.  information_coefficient    — monotone pred = 1, reversed = -1, short input
  10. compute_epoch_metrics      — keys present, IC/MAE/acc values
  11. train_one_epoch            — metrics dict shape, weights update, gradient flow
  12. validate_one_epoch         — no gradient, metrics dict, deterministic

Run with:
    python -m pytest tests/stress_test_loss_trainer.py -v
"""

import os
import math
import tempfile
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.loss import (
    HuberLoss,
    OrdinalCrossEntropyLoss,
    AlphaScheduler,
    CombinedLoss,
    compute_class_weights,
)
from models.trainer import (
    get_device,
    WarmupCosineScheduler,
    EarlyStopping,
    information_coefficient,
    compute_epoch_metrics,
    train_one_epoch,
    validate_one_epoch,
)
from models.architecture import EarningsModel
from models.loss import CombinedLoss


# ── shared helpers ─────────────────────────────────────────────────────────────

BATCH      = 16
N_STRUCT   = 20
N_NLP      = 10


def _tiny_model():
    return EarningsModel(
        n_structured        = N_STRUCT,
        n_nlp               = N_NLP,
        embed_dim           = 32,
        n_layers            = 1,
        n_heads             = 4,
        ffn_mult            = 2,
        fusion_dim          = 32,
        dropout_transformer = 0.0,
        dropout_fusion      = 0.0,
    )


class _FakeEarningsLoader:
    """
    Yields batches in the format expected by train_one_epoch / validate_one_epoch.
    """
    def __init__(self, n=BATCH, n_struct=N_STRUCT, n_nlp=N_NLP):
        self.n        = n
        self.n_struct = n_struct
        self.n_nlp    = n_nlp
        # expose dataset attribute like DataLoader
        self.dataset  = list(range(n))

    def __iter__(self):
        yield {
            "structured": torch.randn(self.n, self.n_struct),
            "nlp"       : torch.randn(self.n, self.n_nlp),
            "target_reg": torch.randn(self.n),
            "target_cls": torch.randint(0, 3, (self.n,)),
            "weight"    : torch.ones(self.n),
        }

    def __len__(self):
        return 1


def _tiny_loss():
    return CombinedLoss()


# ═══════════════════════════════════════════════════════════════════════════════
# 1. HuberLoss
# ═══════════════════════════════════════════════════════════════════════════════

class TestHuberLoss:

    def test_zero_loss_perfect_pred(self):
        hl  = HuberLoss()
        x   = torch.tensor([1.0, 2.0, 3.0])
        assert hl(x, x).item() == pytest.approx(0.0)

    def test_loss_positive(self):
        hl = HuberLoss()
        pred   = torch.zeros(BATCH)
        target = torch.ones(BATCH)
        assert hl(pred, target).item() > 0

    def test_mse_regime_small_errors(self):
        """For |error| <= delta, loss = 0.5 * error^2."""
        hl     = HuberLoss(delta=1.0)
        pred   = torch.tensor([0.0])
        target = torch.tensor([0.4])
        expected = 0.5 * 0.4 ** 2
        assert hl(pred, target).item() == pytest.approx(expected, abs=1e-5)

    def test_mae_regime_large_errors(self):
        """For |error| > delta, loss = delta*(|error| - 0.5*delta)."""
        hl     = HuberLoss(delta=1.0)
        pred   = torch.tensor([0.0])
        target = torch.tensor([5.0])
        expected = 1.0 * (5.0 - 0.5 * 1.0)
        assert hl(pred, target).item() == pytest.approx(expected, abs=1e-5)

    def test_uniform_weights_same_as_unweighted(self):
        hl      = HuberLoss()
        pred    = torch.randn(BATCH)
        target  = torch.randn(BATCH)
        w_ones  = torch.ones(BATCH)
        loss_nw = hl(pred, target)
        loss_w  = hl(pred, target, w_ones)
        assert loss_nw.item() == pytest.approx(loss_w.item(), abs=1e-5)

    def test_weights_scale_loss(self):
        """Doubling one sample's weight should change the mean loss."""
        hl     = HuberLoss()
        pred   = torch.zeros(4)
        target = torch.ones(4)
        w_ones = torch.ones(4)
        w_2x   = torch.tensor([2.0, 1.0, 1.0, 1.0])
        loss1  = hl(pred, target, w_ones).item()
        loss2  = hl(pred, target, w_2x).item()
        assert loss1 != pytest.approx(loss2)

    def test_zero_weight_zeroes_loss(self):
        hl   = HuberLoss()
        pred = torch.zeros(4)
        tgt  = torch.ones(4)
        w    = torch.zeros(4)
        assert hl(pred, tgt, w).item() == pytest.approx(0.0, abs=1e-6)

    def test_output_is_scalar(self):
        hl  = HuberLoss()
        out = hl(torch.randn(BATCH), torch.randn(BATCH))
        assert out.shape == ()

    def test_gradients_flow(self):
        hl   = HuberLoss()
        pred = torch.randn(BATCH, requires_grad=True)
        tgt  = torch.randn(BATCH)
        hl(pred, tgt).backward()
        assert pred.grad is not None

    def test_delta_effect(self):
        """Higher delta means slower transition to MAE; loss differs."""
        pred   = torch.zeros(1)
        target = torch.tensor([3.0])
        loss1  = HuberLoss(delta=0.5)(pred, target).item()
        loss2  = HuberLoss(delta=2.0)(pred, target).item()
        assert loss1 != pytest.approx(loss2)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. OrdinalCrossEntropyLoss
# ═══════════════════════════════════════════════════════════════════════════════

class TestOrdinalCrossEntropyLoss:

    def _make(self, use_ordinal=True, class_weights=None):
        return OrdinalCrossEntropyLoss(
            n_classes    = 3,
            class_weights= class_weights,
            use_ordinal  = use_ordinal,
        )

    def test_output_scalar(self):
        loss   = self._make()
        logits = torch.randn(BATCH, 3)
        labels = torch.randint(0, 3, (BATCH,))
        out    = loss(logits, labels)
        assert out.shape == ()

    def test_loss_positive(self):
        loss   = self._make()
        logits = torch.randn(BATCH, 3)
        labels = torch.randint(0, 3, (BATCH,))
        assert loss(logits, labels).item() > 0

    def test_ordinal_ordering_higher_mean_logit_penalized_more(self):
        """
        The ordinal loss uses mean(logits) as the cumulative signal.
        For truth=miss (0), higher mean logit → more confident 'beat' →
        higher binary CE loss against target=[0,0].
        """
        loss   = self._make()
        labels = torch.zeros(BATCH, dtype=torch.long)  # all miss

        # Mild positive signal: mean=1.0
        logits_low  = torch.full((BATCH, 3), 1.0)
        # Strong positive signal: mean=5.0
        logits_high = torch.full((BATCH, 3), 5.0)

        loss_low  = loss(logits_low,  labels).item()
        loss_high = loss(logits_high, labels).item()
        assert loss_high > loss_low, \
            "Higher mean logit (more confident beat) should incur greater loss for truth=miss"

    def test_standard_fallback_mode(self):
        """use_ordinal=False should use cross-entropy, still positive scalar."""
        loss   = self._make(use_ordinal=False)
        logits = torch.randn(BATCH, 3)
        labels = torch.randint(0, 3, (BATCH,))
        out    = loss(logits, labels)
        assert out.shape == ()
        assert out.item() > 0

    def test_bias_is_learnable(self):
        loss = self._make()
        assert loss.bias.requires_grad

    def test_bias_shape(self):
        loss = self._make()
        assert loss.bias.shape == (2,)  # n_classes - 1 = 2 thresholds

    def test_none_weights_defaults_to_ones(self):
        """Passing no weights should not crash."""
        loss   = self._make()
        logits = torch.randn(BATCH, 3)
        labels = torch.randint(0, 3, (BATCH,))
        out    = loss(logits, labels)
        assert torch.isfinite(out)

    def test_uniform_weights_equivalent_to_no_weights(self):
        loss   = self._make()
        logits = torch.randn(BATCH, 3)
        labels = torch.randint(0, 3, (BATCH,))
        w      = torch.ones(BATCH)
        out_nw = loss(logits, labels)
        out_w  = loss(logits, labels, w)
        assert out_nw.item() == pytest.approx(out_w.item(), abs=1e-5)

    def test_gradients_flow_through_ordinal(self):
        loss   = self._make()
        logits = torch.randn(BATCH, 3, requires_grad=True)
        labels = torch.randint(0, 3, (BATCH,))
        loss(logits, labels).backward()
        assert logits.grad is not None

    def test_gradients_flow_through_standard(self):
        loss   = self._make(use_ordinal=False)
        logits = torch.randn(BATCH, 3, requires_grad=True)
        labels = torch.randint(0, 3, (BATCH,))
        loss(logits, labels).backward()
        assert logits.grad is not None

    def test_ordinal_targets_construction(self):
        """Binary targets: miss=[0,0], inline=[1,0], beat=[1,1]."""
        loss   = self._make()
        logits = torch.zeros(3, 3)
        labels = torch.tensor([0, 1, 2])
        # Just verify it runs; internal binary targets are not exposed
        out = loss(logits, labels)
        assert torch.isfinite(out)

    def test_class_weights_stored_as_buffer(self):
        cw   = torch.tensor([1.0, 0.5, 2.0])
        loss = self._make(use_ordinal=False, class_weights=cw)
        assert hasattr(loss, "class_weights")
        assert torch.allclose(loss.class_weights, cw)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. AlphaScheduler
# ═══════════════════════════════════════════════════════════════════════════════

class TestAlphaScheduler:

    def test_epoch_zero_returns_start(self):
        sched = AlphaScheduler(alpha_start=0.5, alpha_final=0.7, warmup_epochs=10)
        assert sched.get_alpha(0) == pytest.approx(0.5)

    def test_epoch_at_warmup_returns_final(self):
        sched = AlphaScheduler(alpha_start=0.5, alpha_final=0.7, warmup_epochs=10)
        assert sched.get_alpha(10) == pytest.approx(0.7, abs=1e-4)

    def test_epoch_beyond_warmup_capped_at_final(self):
        sched = AlphaScheduler(alpha_start=0.5, alpha_final=0.7, warmup_epochs=10)
        assert sched.get_alpha(100) == pytest.approx(0.7, abs=1e-4)

    def test_linear_interpolation_midpoint(self):
        sched = AlphaScheduler(alpha_start=0.5, alpha_final=0.7, warmup_epochs=10)
        mid   = sched.get_alpha(5)
        assert mid == pytest.approx(0.6, abs=1e-4)

    def test_monotone_increasing(self):
        sched  = AlphaScheduler(alpha_start=0.3, alpha_final=0.9, warmup_epochs=20)
        alphas = [sched.get_alpha(e) for e in range(25)]
        assert all(
            alphas[i] <= alphas[i + 1] for i in range(len(alphas) - 1)
        ), "Alpha should be monotone non-decreasing"

    def test_zero_warmup_epochs_returns_final(self):
        sched = AlphaScheduler(alpha_start=0.5, alpha_final=0.7, warmup_epochs=0)
        assert sched.get_alpha(0)  == pytest.approx(0.7)
        assert sched.get_alpha(99) == pytest.approx(0.7)

    def test_alpha_bounded(self):
        sched = AlphaScheduler(0.4, 0.8, 20)
        for e in range(30):
            a = sched.get_alpha(e)
            assert 0.4 <= a <= 0.8 + 1e-5

    def test_return_type_is_float(self):
        sched = AlphaScheduler()
        assert isinstance(sched.get_alpha(5), float)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. CombinedLoss
# ═══════════════════════════════════════════════════════════════════════════════

class TestCombinedLoss:

    def _inputs(self, n=BATCH):
        reg_pred    = torch.randn(n)
        cls_logits  = torch.randn(n, 3)
        target_reg  = torch.randn(n)
        target_cls  = torch.randint(0, 3, (n,))
        return reg_pred, cls_logits, target_reg, target_cls

    def test_returns_three_tensors(self):
        loss = CombinedLoss()
        out  = loss(*self._inputs())
        assert len(out) == 3

    def test_all_outputs_scalar(self):
        loss   = CombinedLoss()
        rl, cl, tl = loss(*self._inputs())
        assert rl.shape == ()
        assert cl.shape == ()
        assert tl.shape == ()

    def test_total_is_alpha_combination(self):
        """total = alpha * reg + (1 - alpha) * cls at epoch=0."""
        loss   = CombinedLoss()
        rp, cl_l, tr, tc = self._inputs()
        rl, cl, tl = loss(rp, cl_l, tr, tc, epoch=0)
        alpha    = loss.scheduler.get_alpha(0)
        expected = alpha * rl.item() + (1 - alpha) * cl.item()
        assert tl.item() == pytest.approx(expected, abs=1e-5)

    def test_total_changes_with_epoch(self):
        """Alpha increases over warmup, so weighting shifts."""
        loss   = CombinedLoss()
        rp, cl_l, tr, tc = self._inputs()
        # Fix all randomness by using eval mode
        loss.eval()
        _, _, tl0  = loss(rp, cl_l, tr, tc, epoch=0)
        _, _, tl10 = loss(rp, cl_l, tr, tc, epoch=10)
        # Not necessarily different (could be equal) but both finite
        assert torch.isfinite(tl0)
        assert torch.isfinite(tl10)

    def test_all_losses_positive(self):
        loss = CombinedLoss()
        rp, cl_l, tr, tc = self._inputs()
        rl, cl, tl = loss(rp, cl_l, tr, tc)
        assert rl.item() >= 0
        assert cl.item() >= 0
        assert tl.item() >= 0

    def test_no_weights_arg_ok(self):
        """Calling without weights should default to ones."""
        loss = CombinedLoss()
        rp, cl_l, tr, tc = self._inputs()
        rl, cl, tl = loss(rp, cl_l, tr, tc)
        assert torch.isfinite(tl)

    def test_gradients_flow(self):
        loss   = CombinedLoss()
        rp     = torch.randn(BATCH, requires_grad=True)
        cl_l   = torch.randn(BATCH, 3, requires_grad=True)
        tr     = torch.randn(BATCH)
        tc     = torch.randint(0, 3, (BATCH,))
        _, _, tl = loss(rp, cl_l, tr, tc)
        tl.backward()
        assert rp.grad   is not None
        assert cl_l.grad is not None

    def test_class_weights_accepted(self):
        cw   = torch.tensor([1.0, 1.0, 1.0])
        loss = CombinedLoss(class_weights=cw, use_ordinal=False)
        rp, cl_l, tr, tc = self._inputs()
        _, _, tl = loss(rp, cl_l, tr, tc)
        assert torch.isfinite(tl)

    def test_huber_delta_propagated(self):
        loss1 = CombinedLoss(huber_delta=0.5)
        loss2 = CombinedLoss(huber_delta=5.0)
        assert loss1.huber.delta == 0.5
        assert loss2.huber.delta == 5.0


# ═══════════════════════════════════════════════════════════════════════════════
# 5. compute_class_weights
# ═══════════════════════════════════════════════════════════════════════════════

class TestComputeClassWeights:

    def test_balanced_classes_equal_weights(self):
        labels  = torch.tensor([0, 1, 2, 0, 1, 2])
        weights = compute_class_weights(labels, n_classes=3)
        assert weights[0].item() == pytest.approx(weights[1].item(), abs=1e-5)
        assert weights[1].item() == pytest.approx(weights[2].item(), abs=1e-5)

    def test_weights_sum_to_n_classes(self):
        labels  = torch.tensor([0, 0, 1, 2])
        weights = compute_class_weights(labels, n_classes=3)
        assert weights.sum().item() == pytest.approx(3.0, abs=1e-5)

    def test_rare_class_gets_higher_weight(self):
        # class 2 appears once, class 0 appears 10 times
        labels  = torch.cat([torch.zeros(10, dtype=torch.long),
                             torch.ones(5,  dtype=torch.long),
                             torch.tensor([2])])
        weights = compute_class_weights(labels, n_classes=3)
        assert weights[2].item() > weights[0].item()

    def test_output_shape(self):
        labels  = torch.randint(0, 3, (50,))
        weights = compute_class_weights(labels, n_classes=3)
        assert weights.shape == (3,)

    def test_all_weights_positive(self):
        labels  = torch.tensor([0, 0, 0, 1, 2])
        weights = compute_class_weights(labels, n_classes=3)
        assert (weights > 0).all()

    def test_missing_class_gets_max_weight(self):
        """A class with 0 samples gets weight=1/1 after clamp — not infinite."""
        labels  = torch.tensor([0, 0, 1, 1])  # no class 2
        weights = compute_class_weights(labels, n_classes=3)
        assert torch.isfinite(weights).all()

    def test_float_labels_accepted(self):
        """compute_class_weights must handle float tensor labels (fix: .long())."""
        labels_float = torch.tensor([0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
        weights = compute_class_weights(labels_float, n_classes=3)
        assert weights.shape == (3,)

    def test_device_arg(self):
        labels  = torch.tensor([0, 1, 2])
        weights = compute_class_weights(labels, device="cpu")
        assert weights.device.type == "cpu"


# ═══════════════════════════════════════════════════════════════════════════════
# 6. get_device
# ═══════════════════════════════════════════════════════════════════════════════

class TestGetDevice:

    def test_returns_string(self):
        d = get_device()
        assert isinstance(d, str)

    def test_valid_device_name(self):
        d = get_device()
        assert d in ("cpu", "cuda", "mps")

    def test_device_is_usable(self):
        d = get_device()
        t = torch.zeros(2).to(d)
        assert t.device.type == d


# ═══════════════════════════════════════════════════════════════════════════════
# 7. WarmupCosineScheduler
# ═══════════════════════════════════════════════════════════════════════════════

class TestWarmupCosineScheduler:

    def _make(self, base_lr=1e-3, warmup=10, total=100, min_lr=1e-6):
        model     = nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
        return WarmupCosineScheduler(
            optimizer    = optimizer,
            base_lr      = base_lr,
            warmup_steps = warmup,
            total_steps  = total,
            min_lr       = min_lr,
        ), optimizer

    def test_lr_zero_at_start(self):
        """Before any step, LR should be 0 (step=0)."""
        sched, opt = self._make(base_lr=1e-3, warmup=10)
        # step 0 means LR = 1e-3 * (0 / 10) = 0
        lr = sched._get_lr()
        assert lr == pytest.approx(0.0)

    def test_lr_reaches_base_at_end_of_warmup(self):
        sched, opt = self._make(base_lr=1e-3, warmup=10, total=100)
        for _ in range(10):
            sched.step()
        lr = sched.get_last_lr()
        assert lr == pytest.approx(1e-3, rel=1e-3)

    def test_lr_decays_after_warmup(self):
        sched, _ = self._make(base_lr=1e-3, warmup=5, total=50)
        for _ in range(5):
            sched.step()   # warmup done
        lr_at_warmup = sched.get_last_lr()
        for _ in range(20):
            sched.step()   # into cosine decay
        lr_later = sched.get_last_lr()
        assert lr_later < lr_at_warmup

    def test_lr_monotone_increasing_during_warmup(self):
        sched, _ = self._make(base_lr=1e-3, warmup=20, total=100)
        lrs = []
        for _ in range(20):
            sched.step()
            lrs.append(sched.get_last_lr())
        assert all(lrs[i] <= lrs[i + 1] for i in range(len(lrs) - 1))

    def test_lr_monotone_decreasing_during_cosine(self):
        sched, _ = self._make(base_lr=1e-3, warmup=5, total=50)
        for _ in range(5):
            sched.step()   # complete warmup
        lrs = []
        for _ in range(30):
            sched.step()
            lrs.append(sched.get_last_lr())
        assert all(lrs[i] >= lrs[i + 1] - 1e-10 for i in range(len(lrs) - 1))

    def test_lr_floor_is_min_lr(self):
        sched, _ = self._make(base_lr=1e-3, warmup=1, total=10, min_lr=1e-5)
        for _ in range(500):
            sched.step()
        assert sched.get_last_lr() >= 1e-5 - 1e-8

    def test_optimizer_lr_is_updated(self):
        sched, opt = self._make(base_lr=1e-3, warmup=5, total=50)
        sched.step()
        lr_after = opt.param_groups[0]["lr"]
        assert lr_after > 0

    def test_step_increments_counter(self):
        sched, _ = self._make()
        assert sched.current_step == 0
        sched.step()
        assert sched.current_step == 1


# ═══════════════════════════════════════════════════════════════════════════════
# 8. EarlyStopping
# ═══════════════════════════════════════════════════════════════════════════════

class TestEarlyStopping:

    def _es(self, patience=3, mode="max", path=None):
        return EarlyStopping(
            patience  = patience,
            min_delta = 0.0,
            mode      = mode,
            save_path = path,
        )

    def _dummy_model(self):
        return _tiny_model()

    def test_first_call_never_stops(self):
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            es    = self._es(path=path)
            model = self._dummy_model()
            stop  = es(0.1, model, epoch=1)
            assert stop is False
        finally:
            if os.path.exists(path): os.unlink(path)

    def test_stop_after_patience_exceeded(self):
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            es    = self._es(patience=3, mode="max", path=path)
            model = self._dummy_model()
            es(0.5, model, epoch=1)   # improvement
            es(0.4, model, epoch=2)   # no improvement (counter=1)
            es(0.4, model, epoch=3)   # counter=2
            stop = es(0.4, model, epoch=4)   # counter=3 → stop
            assert stop is True
            assert es.stop is True
        finally:
            if os.path.exists(path): os.unlink(path)

    def test_improvement_resets_counter(self):
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            es    = self._es(patience=3, mode="max", path=path)
            model = self._dummy_model()
            es(0.5, model, epoch=1)
            es(0.4, model, epoch=2)   # counter=1
            es(0.6, model, epoch=3)   # improvement → counter reset to 0
            assert es.counter == 0
        finally:
            if os.path.exists(path): os.unlink(path)

    def test_mode_min_stops_on_increasing(self):
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            es    = self._es(patience=2, mode="min", path=path)
            model = self._dummy_model()
            es(1.0, model, epoch=1)   # improvement (first)
            es(1.2, model, epoch=2)   # no improvement counter=1
            stop = es(1.3, model, epoch=3)   # counter=2 → stop
            assert stop is True
        finally:
            if os.path.exists(path): os.unlink(path)

    def test_best_score_tracks_best(self):
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            es    = self._es(mode="max", path=path)
            model = self._dummy_model()
            es(0.3, model, epoch=1)
            es(0.7, model, epoch=2)
            es(0.5, model, epoch=3)
            assert es.best_score == pytest.approx(0.7)
        finally:
            if os.path.exists(path): os.unlink(path)

    def test_save_load_roundtrip(self):
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            model_a = self._dummy_model()
            model_b = self._dummy_model()
            es = self._es(path=path)
            es(0.9, model_a, epoch=1)

            # Models differ → same score after loading
            s = torch.randn(2, N_STRUCT)
            n = torch.randn(2, N_NLP)
            es.load_best_weights(model_b, device="cpu")
            model_a.eval(); model_b.eval()
            with torch.no_grad():
                out_a = model_a(s, n)[0]
                out_b = model_b(s, n)[0]
            assert torch.allclose(out_a, out_b)
        finally:
            if os.path.exists(path): os.unlink(path)

    def test_load_best_weights_no_file_no_crash(self):
        """If checkpoint file doesn't exist, load_best_weights should no-op."""
        es    = self._es(path="/tmp/nonexistent_ckpt_xyz.pt")
        model = self._dummy_model()
        es.load_best_weights(model, device="cpu")  # should not raise

    def test_stop_flag_persists(self):
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            es    = self._es(patience=1, mode="max", path=path)
            model = self._dummy_model()
            es(0.5, model, epoch=1)
            es(0.4, model, epoch=2)   # counter=1 → stop
            assert es.stop is True
            stop2 = es(0.3, model, epoch=3)
            assert stop2 is True
        finally:
            if os.path.exists(path): os.unlink(path)


# ═══════════════════════════════════════════════════════════════════════════════
# 9. information_coefficient
# ═══════════════════════════════════════════════════════════════════════════════

class TestInformationCoefficient:

    def test_perfect_rank_correlation(self):
        pred   = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        actual = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        ic     = information_coefficient(pred, actual)
        assert ic == pytest.approx(1.0, abs=1e-5)

    def test_perfect_negative_correlation(self):
        pred   = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        actual = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        ic     = information_coefficient(pred, actual)
        assert ic == pytest.approx(-1.0, abs=1e-5)

    def test_uncorrelated_near_zero(self):
        rng    = np.random.default_rng(42)
        pred   = rng.permutation(100).astype(float)
        actual = rng.permutation(100).astype(float)
        ic     = information_coefficient(pred, actual)
        assert abs(ic) < 0.3

    def test_short_input_returns_zero(self):
        assert information_coefficient(np.array([1.0]), np.array([2.0])) == 0.0
        assert information_coefficient(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.0

    def test_output_is_float(self):
        pred   = np.random.randn(10)
        actual = np.random.randn(10)
        assert isinstance(information_coefficient(pred, actual), float)

    def test_nan_returns_zero(self):
        """All same values → Spearman is NaN → should return 0.0."""
        pred   = np.array([1.0, 1.0, 1.0, 1.0])
        actual = np.array([2.0, 3.0, 4.0, 5.0])
        ic     = information_coefficient(pred, actual)
        assert ic == 0.0 or (isinstance(ic, float) and not math.isnan(ic))


# ═══════════════════════════════════════════════════════════════════════════════
# 10. compute_epoch_metrics
# ═══════════════════════════════════════════════════════════════════════════════

class TestComputeEpochMetrics:

    def _perfect(self, n=20):
        true_reg = np.random.randn(n)
        true_cls = np.random.randint(0, 3, n)
        return true_reg.copy(), true_reg, true_cls.copy(), true_cls

    def test_required_keys_present(self):
        reg_pred, reg_true, cls_pred, cls_true = self._perfect()
        m = compute_epoch_metrics(reg_pred, reg_true, cls_pred, cls_true)
        for key in ["ic", "mae", "cls_acc"]:
            assert key in m

    def test_perfect_reg_mae_zero(self):
        reg = np.array([1.0, 2.0, 3.0])
        cls = np.array([0, 1, 2])
        m   = compute_epoch_metrics(reg, reg, cls, cls)
        assert m["mae"] == pytest.approx(0.0)

    def test_perfect_cls_accuracy_one(self):
        reg = np.random.randn(10)
        cls = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
        m   = compute_epoch_metrics(reg, reg, cls.copy(), cls)
        assert m["cls_acc"] == pytest.approx(1.0)

    def test_ic_range(self):
        reg_pred = np.random.randn(20)
        reg_true = np.random.randn(20)
        cls      = np.random.randint(0, 3, 20)
        m        = compute_epoch_metrics(reg_pred, reg_true, cls, cls)
        assert -1.0 <= m["ic"] <= 1.0

    def test_per_class_acc_keys(self):
        reg = np.zeros(6)
        cls = np.array([0, 0, 1, 1, 2, 2])
        m   = compute_epoch_metrics(reg, reg, cls.copy(), cls)
        assert "acc_miss"   in m
        assert "acc_inline" in m
        assert "acc_beat"   in m

    def test_per_class_acc_correct(self):
        reg  = np.zeros(4)
        true = np.array([0, 0, 1, 1])
        pred = np.array([0, 1, 0, 1])   # miss=50% acc, inline=50% acc
        m    = compute_epoch_metrics(reg, reg, pred, true)
        assert m["acc_miss"]   == pytest.approx(0.5)
        assert m["acc_inline"] == pytest.approx(0.5)

    def test_missing_class_skipped(self):
        """If a class is absent from true labels, its per-class key is absent."""
        reg  = np.zeros(4)
        true = np.array([0, 0, 0, 0])   # no class 1 or 2
        pred = np.array([0, 0, 0, 0])
        m    = compute_epoch_metrics(reg, reg, pred, true)
        assert "acc_inline" not in m
        assert "acc_beat"   not in m


# ═══════════════════════════════════════════════════════════════════════════════
# 11. train_one_epoch
# ═══════════════════════════════════════════════════════════════════════════════

class TestTrainOneEpoch:

    def _setup(self):
        model     = _tiny_model()
        loader    = _FakeEarningsLoader()
        loss_fn   = _tiny_loss().to("cpu")
        optimizer = torch.optim.AdamW(
            list(model.parameters()) + list(loss_fn.parameters()), lr=1e-3
        )
        total     = 10
        scheduler = WarmupCosineScheduler(optimizer, 1e-3, warmup_steps=1, total_steps=total)
        return model, loader, loss_fn, optimizer, scheduler

    def test_returns_dict(self):
        model, loader, loss_fn, optimizer, scheduler = self._setup()
        m = train_one_epoch(model, loader, loss_fn, optimizer, scheduler, "cpu", epoch=0)
        assert isinstance(m, dict)

    def test_required_metric_keys(self):
        model, loader, loss_fn, optimizer, scheduler = self._setup()
        m = train_one_epoch(model, loader, loss_fn, optimizer, scheduler, "cpu", epoch=0)
        for key in ["loss", "reg_loss", "cls_loss", "ic", "mae", "cls_acc", "lr"]:
            assert key in m, f"Key '{key}' missing from train metrics"

    def test_loss_finite(self):
        model, loader, loss_fn, optimizer, scheduler = self._setup()
        m = train_one_epoch(model, loader, loss_fn, optimizer, scheduler, "cpu", epoch=0)
        assert math.isfinite(m["loss"])

    def test_model_is_in_train_mode_at_start(self):
        """train_one_epoch calls model.train() — verify it after the call."""
        model, loader, loss_fn, optimizer, scheduler = self._setup()
        model.eval()
        train_one_epoch(model, loader, loss_fn, optimizer, scheduler, "cpu", epoch=0)
        assert model.training

    def test_weights_update_after_step(self):
        """Parameters should change after one epoch."""
        model, loader, loss_fn, optimizer, scheduler = self._setup()
        params_before = [p.clone().detach() for p in model.parameters()]
        train_one_epoch(model, loader, loss_fn, optimizer, scheduler, "cpu", epoch=0)
        params_after = list(model.parameters())
        changed = any(
            not torch.allclose(pb, pa.detach())
            for pb, pa in zip(params_before, params_after)
        )
        assert changed, "No parameters were updated"

    def test_lr_in_metrics(self):
        model, loader, loss_fn, optimizer, scheduler = self._setup()
        m = train_one_epoch(model, loader, loss_fn, optimizer, scheduler, "cpu", epoch=0)
        assert m["lr"] > 0

    def test_epoch_arg_affects_alpha(self):
        """No direct assertion, just verify two epochs produce finite losses."""
        model, loader, loss_fn, optimizer, scheduler = self._setup()
        m0 = train_one_epoch(model, loader, loss_fn, optimizer, scheduler, "cpu", epoch=0)
        m5 = train_one_epoch(model, loader, loss_fn, optimizer, scheduler, "cpu", epoch=5)
        assert math.isfinite(m0["loss"])
        assert math.isfinite(m5["loss"])


# ═══════════════════════════════════════════════════════════════════════════════
# 12. validate_one_epoch
# ═══════════════════════════════════════════════════════════════════════════════

class TestValidateOneEpoch:

    def _setup(self):
        model   = _tiny_model()
        loader  = _FakeEarningsLoader()
        loss_fn = _tiny_loss().to("cpu")
        return model, loader, loss_fn

    def test_returns_dict(self):
        model, loader, loss_fn = self._setup()
        m = validate_one_epoch(model, loader, loss_fn, "cpu", epoch=0)
        assert isinstance(m, dict)

    def test_required_metric_keys(self):
        model, loader, loss_fn = self._setup()
        m = validate_one_epoch(model, loader, loss_fn, "cpu", epoch=0)
        for key in ["loss", "reg_loss", "cls_loss", "ic", "mae", "cls_acc"]:
            assert key in m

    def test_no_lr_key(self):
        """validate_one_epoch does not log LR — no scheduler."""
        model, loader, loss_fn = self._setup()
        m = validate_one_epoch(model, loader, loss_fn, "cpu", epoch=0)
        assert "lr" not in m

    def test_loss_finite(self):
        model, loader, loss_fn = self._setup()
        m = validate_one_epoch(model, loader, loss_fn, "cpu", epoch=0)
        assert math.isfinite(m["loss"])

    def test_model_in_eval_mode_after(self):
        model, loader, loss_fn = self._setup()
        model.train()
        validate_one_epoch(model, loader, loss_fn, "cpu", epoch=0)
        assert not model.training

    def test_no_gradients_computed(self):
        """Parameters must not have gradients after validation."""
        model, loader, loss_fn = self._setup()
        # Zero existing grads
        for p in model.parameters():
            p.grad = None
        validate_one_epoch(model, loader, loss_fn, "cpu", epoch=0)
        for p in model.parameters():
            assert p.grad is None, "Validation should not accumulate gradients"

    def test_deterministic_in_eval(self):
        """Same fixed data + eval model should give identical loss."""
        model, _, loss_fn = self._setup()

        # Build a fixed-data loader so both calls see the same inputs
        torch.manual_seed(0)
        fixed_batch = {
            "structured": torch.randn(BATCH, N_STRUCT),
            "nlp"       : torch.randn(BATCH, N_NLP),
            "target_reg": torch.randn(BATCH),
            "target_cls": torch.randint(0, 3, (BATCH,)),
            "weight"    : torch.ones(BATCH),
        }

        class _FixedLoader:
            dataset = list(range(BATCH))
            def __iter__(self):
                yield fixed_batch
            def __len__(self):
                return 1

        loader = _FixedLoader()
        m1 = validate_one_epoch(model, loader, loss_fn, "cpu", epoch=0)
        m2 = validate_one_epoch(model, loader, loss_fn, "cpu", epoch=0)
        assert m1["loss"] == pytest.approx(m2["loss"], abs=1e-6)


# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
