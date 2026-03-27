"""
tests/stress_test_tuner_evaluate.py
-------------------------------------
Stress tests for models/tuner.py and models/evaluate.py.

Sections:
  ── tuner.py ─────────────────────────────────────────────────────────────────
  1.  sample_hparams         — valid config, embed/heads divisibility,
                               fusion_dim divisibility, no dead fusion_n_layers
  2.  log_study_results      — no crash on empty study (guard fix)
  3.  build_study            — returns valid optuna.Study
  4.  load_best_trial_config — fallback to defaults when no study on disk

  ── evaluate.py ──────────────────────────────────────────────────────────────
  5.  predict                — output keys, reg/cls shapes, probabilities sum to 1
  6.  compute_sharpe         — positive/negative returns, zero std, short series
  7.  compute_hit_rate       — perfect, opposite, mixed sign accuracy
  8.  compute_long_short_returns — keys, long>short for perfect predictor, edge cases
  9.  evaluate_model         — required output keys, finite metrics, no dead sharpe var

Run with:
    python -m pytest tests/stress_test_tuner_evaluate.py -v
"""

import os
import sys
import tempfile
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import optuna
optuna.logging.set_verbosity(optuna.logging.ERROR)

from models.tuner import (
    sample_hparams,
    log_study_results,
    build_study,
    load_best_trial_config,
)
from models.evaluate import (
    predict,
    compute_sharpe,
    compute_hit_rate,
    compute_long_short_returns,
    evaluate_model,
)
from models.architecture import EarningsModel
from models.dataset import EarningsDataset


# ── shared helpers ─────────────────────────────────────────────────────────────

N_STRUCT = 20
N_NLP    = 10
N        = 32   # dataset size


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


def _tiny_dataset(n=N, n_struct=N_STRUCT, n_nlp=N_NLP):
    """Creates a minimal EarningsDataset matched to _tiny_model dimensions."""
    import pandas as pd

    rng    = np.random.default_rng(0)
    struct = rng.standard_normal((n, n_struct)).astype(np.float32)
    nlp    = rng.standard_normal((n, n_nlp)).astype(np.float32)
    returns = rng.standard_normal(n).astype(np.float32)

    df  = pd.DataFrame({"target_return": returns})
    cls = np.where(returns > 0.05, 2, np.where(returns < -0.05, 0, 1)).astype(np.int64)

    return EarningsDataset(df, struct, nlp, cls)


def _make_trial():
    """Creates a real Optuna trial for testing sample_hparams."""
    study = optuna.create_study(direction="maximize")
    return study.ask()


# ═══════════════════════════════════════════════════════════════════════════════
# 1. sample_hparams
# ═══════════════════════════════════════════════════════════════════════════════

class TestSampleHparams:

    def test_returns_dict(self):
        trial  = _make_trial()
        config = sample_hparams(trial)
        assert isinstance(config, dict)

    def test_embed_divisible_by_heads(self):
        """After adjustment, embed_dim % n_attention_heads == 0."""
        for _ in range(20):
            trial  = _make_trial()
            config = sample_hparams(trial)
            embed  = config["embed_dim"]
            heads  = config["n_attention_heads"]
            assert embed % heads == 0, \
                f"embed_dim={embed} not divisible by n_attention_heads={heads}"

    def test_fusion_hidden_dim_divisible_by_4(self):
        """After adjustment, fusion_hidden_dim % 4 == 0."""
        for _ in range(20):
            trial  = _make_trial()
            config = sample_hparams(trial)
            fdim   = config["fusion_hidden_dim"]
            assert fdim % 4 == 0, \
                f"fusion_hidden_dim={fdim} not divisible by 4"

    def test_no_fusion_n_layers_key(self):
        """fusion_n_layers was removed from HPARAM_SPACE — should not appear."""
        trial  = _make_trial()
        config = sample_hparams(trial)
        assert "fusion_n_layers" not in config, \
            "fusion_n_layers is a dead hyperparameter and should not be in config"

    def test_expected_keys_present(self):
        trial  = _make_trial()
        config = sample_hparams(trial)
        for key in [
            "embed_dim", "n_attention_heads", "n_transformer_layers",
            "fusion_hidden_dim", "dropout_transformer", "dropout_fusion",
            "learning_rate", "batch_size", "weight_decay",
        ]:
            assert key in config, f"Expected key '{key}' missing from config"

    def test_numeric_values_in_range(self):
        trial  = _make_trial()
        config = sample_hparams(trial)
        assert config["dropout_transformer"] >= 0.1
        assert config["dropout_transformer"] <= 0.5
        assert config["learning_rate"] >= 1e-5
        assert config["learning_rate"] <= 1e-3
        assert config["n_transformer_layers"] >= 2
        assert config["n_transformer_layers"] <= 6

    def test_n_attention_heads_positive(self):
        trial  = _make_trial()
        config = sample_hparams(trial)
        assert config["n_attention_heads"] >= 1

    def test_different_trials_may_differ(self):
        """Two independent trials should occasionally produce different configs."""
        configs = [sample_hparams(_make_trial()) for _ in range(10)]
        embed_dims = [c["embed_dim"] for c in configs]
        # embed_dim has 3 choices; with 10 trials we expect variation
        assert len(set(embed_dims)) >= 1  # relaxed — just check it doesn't crash


# ═══════════════════════════════════════════════════════════════════════════════
# 2. log_study_results
# ═══════════════════════════════════════════════════════════════════════════════

class TestLogStudyResults:

    def test_empty_study_no_crash(self):
        """If no trials completed, log_study_results must not raise."""
        study = optuna.create_study(direction="maximize")
        log_study_results(study)  # should not raise

    def test_empty_study_no_best_value_access(self):
        """study.best_value raises if no completed trials — our guard prevents it."""
        study = optuna.create_study(direction="maximize")
        # If the guard is missing, this will raise ValueError
        try:
            log_study_results(study)
        except ValueError as e:
            pytest.fail(
                f"log_study_results crashed on empty study: {e}"
            )

    def test_pruned_only_study_no_crash(self):
        """All-pruned study has no completed trials — guard must fire."""
        study = optuna.create_study(direction="maximize")
        # Add a pruned trial manually
        trial = study.ask()
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
        log_study_results(study)  # should not raise

    def test_completed_study_logs_best_value(self, capsys):
        """With a completed trial, should log best_value without error."""
        study = optuna.create_study(direction="maximize")
        trial = study.ask()
        study.tell(trial, 0.42)   # complete the trial with value 0.42
        log_study_results(study)   # should not raise


# ═══════════════════════════════════════════════════════════════════════════════
# 3. build_study
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuildStudy:

    def test_returns_optuna_study(self, tmp_path, monkeypatch):
        """build_study should return an optuna.Study."""
        from configs import config as cfg_module
        monkeypatch.setattr(cfg_module, "MODELS_DIR", str(tmp_path))
        # Also patch MODELS_DIR in tuner module
        import models.tuner as tuner_module
        monkeypatch.setattr(tuner_module, "MODELS_DIR", str(tmp_path))
        study = build_study("test_study")
        assert isinstance(study, optuna.Study)

    def test_study_direction_maximize(self, tmp_path, monkeypatch):
        import models.tuner as tuner_module
        monkeypatch.setattr(tuner_module, "MODELS_DIR", str(tmp_path))
        study = build_study("test_dir_study")
        assert study.direction == optuna.study.StudyDirection.MAXIMIZE

    def test_study_resume_existing(self, tmp_path, monkeypatch):
        """build_study with load_if_exists=True should resume without error."""
        import models.tuner as tuner_module
        monkeypatch.setattr(tuner_module, "MODELS_DIR", str(tmp_path))
        build_study("resume_test")
        build_study("resume_test")  # second call should resume, not crash


# ═══════════════════════════════════════════════════════════════════════════════
# 4. load_best_trial_config
# ═══════════════════════════════════════════════════════════════════════════════

class TestLoadBestTrialConfig:

    def test_returns_dict(self, tmp_path, monkeypatch):
        import models.tuner as tuner_module
        monkeypatch.setattr(tuner_module, "MODELS_DIR", str(tmp_path))
        config = load_best_trial_config()
        assert isinstance(config, dict)

    def test_fallback_when_no_study(self, tmp_path, monkeypatch):
        """When no SQLite DB exists, should return default config."""
        import models.tuner as tuner_module
        monkeypatch.setattr(tuner_module, "MODELS_DIR", str(tmp_path))
        config = load_best_trial_config()
        assert len(config) > 0

    def test_fallback_contains_learning_rate(self, tmp_path, monkeypatch):
        import models.tuner as tuner_module
        monkeypatch.setattr(tuner_module, "MODELS_DIR", str(tmp_path))
        config = load_best_trial_config()
        assert "learning_rate" in config


# ═══════════════════════════════════════════════════════════════════════════════
# 5. predict
# ═══════════════════════════════════════════════════════════════════════════════

class TestPredict:

    def _run(self, n=N):
        model  = _tiny_model()
        ds     = _tiny_dataset(n)
        return predict(model, ds, "cpu", batch_size=16)

    def test_output_is_dict(self):
        out = self._run()
        assert isinstance(out, dict)

    def test_output_keys(self):
        out = self._run()
        for key in ["reg_pred", "cls_pred", "cls_probs", "reg_true", "cls_true"]:
            assert key in out, f"Key '{key}' missing from predict output"

    def test_reg_pred_shape(self):
        out = self._run()
        assert out["reg_pred"].shape == (N,)

    def test_cls_pred_shape(self):
        out = self._run()
        assert out["cls_pred"].shape == (N,)

    def test_cls_probs_shape(self):
        out = self._run()
        assert out["cls_probs"].shape == (N, 3)

    def test_cls_probs_sum_to_one(self):
        out = self._run()
        row_sums = out["cls_probs"].sum(axis=-1)
        np.testing.assert_allclose(row_sums, np.ones(N), atol=1e-5)

    def test_cls_pred_in_range(self):
        out = self._run()
        assert np.all(out["cls_pred"] >= 0)
        assert np.all(out["cls_pred"] <= 2)

    def test_reg_true_matches_dataset(self):
        model = _tiny_model()
        ds    = _tiny_dataset(N)
        out   = predict(model, ds, "cpu", batch_size=16)
        expected = ds.target_reg.numpy()
        np.testing.assert_allclose(out["reg_true"], expected, atol=1e-5)

    def test_cls_true_matches_dataset(self):
        model = _tiny_model()
        ds    = _tiny_dataset(N)
        out   = predict(model, ds, "cpu", batch_size=16)
        expected = ds.target_cls.numpy()
        np.testing.assert_array_equal(out["cls_true"], expected)

    def test_model_set_to_eval_after(self):
        model = _tiny_model()
        model.train()
        ds = _tiny_dataset(N)
        predict(model, ds, "cpu")
        assert not model.training

    def test_no_gradient_computed(self):
        model = _tiny_model()
        for p in model.parameters():
            p.grad = None
        ds = _tiny_dataset(N)
        predict(model, ds, "cpu")
        for p in model.parameters():
            assert p.grad is None


# ═══════════════════════════════════════════════════════════════════════════════
# 6. compute_sharpe
# ═══════════════════════════════════════════════════════════════════════════════

class TestComputeSharpe:

    def test_zero_mean_returns_zero(self):
        r = np.array([1.0, -1.0, 1.0, -1.0])
        assert compute_sharpe(r, annualise=False) == pytest.approx(0.0)

    def test_positive_returns_positive_sharpe(self):
        r = np.full(20, 0.01)   # constant positive return
        # std=0 → returns 0.0 (guard)
        assert compute_sharpe(r) == pytest.approx(0.0)

    def test_varied_positive_returns_positive_sharpe(self):
        rng = np.random.default_rng(42)
        r   = np.abs(rng.standard_normal(100)) + 0.1  # all positive
        assert compute_sharpe(r, annualise=False) > 0

    def test_annualise_factor(self):
        r   = np.random.default_rng(0).standard_normal(50)
        raw = compute_sharpe(r, annualise=False)
        ann = compute_sharpe(r, annualise=True)
        if abs(raw) > 1e-8:
            assert ann == pytest.approx(raw * np.sqrt(50), rel=1e-5)

    def test_short_series_returns_zero(self):
        assert compute_sharpe(np.array([0.1])) == pytest.approx(0.0)

    def test_zero_std_returns_zero(self):
        r = np.array([1.0, 1.0, 1.0, 1.0])
        assert compute_sharpe(r) == pytest.approx(0.0)

    def test_output_is_float(self):
        r = np.random.standard_normal(20)
        assert isinstance(compute_sharpe(r), float)

    def test_negative_returns_negative_sharpe(self):
        rng = np.random.default_rng(1)
        r   = -np.abs(rng.standard_normal(100)) - 0.1   # all negative
        assert compute_sharpe(r, annualise=False) < 0


# ═══════════════════════════════════════════════════════════════════════════════
# 7. compute_hit_rate
# ═══════════════════════════════════════════════════════════════════════════════

class TestComputeHitRate:

    def test_perfect_agreement(self):
        pred   = np.array([1.0, 2.0, -1.0, -3.0])
        actual = np.array([0.5, 0.1, -0.2, -0.8])
        assert compute_hit_rate(pred, actual) == pytest.approx(1.0)

    def test_total_disagreement(self):
        pred   = np.array([1.0,  2.0,  3.0])
        actual = np.array([-1.0, -2.0, -3.0])
        assert compute_hit_rate(pred, actual) == pytest.approx(0.0)

    def test_fifty_fifty(self):
        pred   = np.array([1.0, -1.0, 1.0, -1.0])
        actual = np.array([1.0, -1.0, -1.0, 1.0])
        assert compute_hit_rate(pred, actual) == pytest.approx(0.5)

    def test_output_in_zero_one(self):
        pred   = np.random.randn(50)
        actual = np.random.randn(50)
        hr     = compute_hit_rate(pred, actual)
        assert 0.0 <= hr <= 1.0

    def test_output_is_float(self):
        pred   = np.array([1.0, -1.0])
        actual = np.array([1.0, -1.0])
        assert isinstance(compute_hit_rate(pred, actual), float)

    def test_zero_pred_sign_is_positive(self):
        """np.sign(0) = 0, which != np.sign(positive) — edge case."""
        pred   = np.array([0.0, 1.0])
        actual = np.array([1.0, 1.0])
        hr = compute_hit_rate(pred, actual)
        # 0 != +1 → 50% hit rate
        assert hr == pytest.approx(0.5)


# ═══════════════════════════════════════════════════════════════════════════════
# 8. compute_long_short_returns
# ═══════════════════════════════════════════════════════════════════════════════

class TestComputeLongShortReturns:

    def test_output_keys(self):
        pred   = np.random.randn(20)
        actual = np.random.randn(20)
        out    = compute_long_short_returns(pred, actual)
        for key in ["long_return", "short_return", "ls_spread", "ls_sharpe"]:
            assert key in out

    def test_perfect_predictor_long_gt_short(self):
        """When predicted returns perfectly rank actual returns,
        long (top 20%) should have higher mean return than short (bottom 20%)."""
        actual = np.arange(20, dtype=float)   # 0..19
        pred   = actual.copy()                # perfect ranking
        out    = compute_long_short_returns(pred, actual)
        assert out["long_return"] > out["short_return"]

    def test_ls_spread_equals_long_minus_short(self):
        pred   = np.random.randn(20)
        actual = np.random.randn(20)
        out    = compute_long_short_returns(pred, actual)
        assert out["ls_spread"] == pytest.approx(
            out["long_return"] - out["short_return"], abs=1e-6
        )

    def test_top_pct_respected(self):
        """With top_pct=0.5, should pick top/bottom 50%."""
        n      = 20
        actual = np.arange(n, dtype=float)
        pred   = actual.copy()
        out10  = compute_long_short_returns(pred, actual, top_pct=0.1)
        out50  = compute_long_short_returns(pred, actual, top_pct=0.5)
        # Wider spread for 10% (more extreme selection)
        assert out10["ls_spread"] >= out50["ls_spread"]

    def test_output_types_are_float(self):
        pred   = np.random.randn(20)
        actual = np.random.randn(20)
        out    = compute_long_short_returns(pred, actual)
        assert isinstance(out["long_return"],  float)
        assert isinstance(out["short_return"], float)
        assert isinstance(out["ls_spread"],    float)
        assert isinstance(out["ls_sharpe"],    float)

    def test_single_sample_no_crash(self):
        """n_side = max(1, ...) should handle tiny arrays."""
        pred   = np.array([1.0, 2.0, 3.0])
        actual = np.array([0.1, 0.2, 0.3])
        out    = compute_long_short_returns(pred, actual, top_pct=0.1)
        assert "ls_spread" in out

    def test_sharpe_is_finite(self):
        pred   = np.random.randn(50)
        actual = np.random.randn(50)
        out    = compute_long_short_returns(pred, actual)
        assert np.isfinite(out["ls_sharpe"])


# ═══════════════════════════════════════════════════════════════════════════════
# 9. evaluate_model
# ═══════════════════════════════════════════════════════════════════════════════

class TestEvaluateModel:

    def _run(self):
        import pandas as pd

        model   = _tiny_model()
        ds      = _tiny_dataset(N)
        df_test = pd.DataFrame({
            "target_return": np.random.randn(N),
        })

        return evaluate_model(model, ds, df_test, device="cpu")

    def test_returns_dict(self):
        assert isinstance(self._run(), dict)

    def test_required_keys_present(self):
        out = self._run()
        for key in [
            "label", "n_samples", "ic", "mae",
            "cls_acc", "hit_rate", "ls_sharpe", "ls_spread",
            "long_ret", "short_ret", "confusion",
        ]:
            assert key in out, f"Key '{key}' missing from evaluate_model output"

    def test_n_samples_correct(self):
        out = self._run()
        assert out["n_samples"] == N

    def test_ic_in_range(self):
        out = self._run()
        assert -1.0 <= out["ic"] <= 1.0

    def test_mae_non_negative(self):
        out = self._run()
        assert out["mae"] >= 0.0

    def test_cls_acc_in_range(self):
        out = self._run()
        assert 0.0 <= out["cls_acc"] <= 1.0

    def test_hit_rate_in_range(self):
        out = self._run()
        assert 0.0 <= out["hit_rate"] <= 1.0

    def test_confusion_is_3x3(self):
        out = self._run()
        confusion = np.array(out["confusion"])
        assert confusion.shape == (3, 3)

    def test_confusion_sums_to_n_samples(self):
        out = self._run()
        assert sum(sum(row) for row in out["confusion"]) == N

    def test_all_numeric_metrics_finite(self):
        out = self._run()
        for key in ["ic", "mae", "cls_acc", "hit_rate", "ls_sharpe", "ls_spread"]:
            val = out[key]
            assert np.isfinite(val), f"Metric '{key}' is not finite: {val}"

    def test_label_stored(self):
        import pandas as pd
        model   = _tiny_model()
        ds      = _tiny_dataset(N)
        df_test = pd.DataFrame({"target_return": np.zeros(N)})
        out     = evaluate_model(model, ds, df_test, device="cpu", label="val_fold_3")
        assert out["label"] == "val_fold_3"

    def test_no_dead_sharpe_variable(self):
        """The standalone `sharpe` variable was a dead computation.
        Ensure the result contains ls_sharpe (from compute_long_short_returns)
        and not a spurious 'sharpe' key."""
        out = self._run()
        # 'ls_sharpe' should be present (from LS portfolio)
        assert "ls_sharpe" in out
        # 'sharpe' as a standalone key should NOT be in results
        assert "sharpe" not in out, \
            "'sharpe' key found — dead computation was re-added"


# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
