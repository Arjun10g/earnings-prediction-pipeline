"""
tests/stress_test_architecture.py
----------------------------------
Stress tests for models/architecture.py.

Sections:
  1. FeatureTokenizer         — shape, values, parameter count
  2. TransformerBlock         — shape, residual, dropout eval/train
  3. StructuredBranch         — shape, pool dimension, no-token-dim leak
  4. NLPBranch                — shape, out_dim attribute
  5. CrossAttentionFusion     — shape, out_dim, no double-projection
  6. RegressionHead           — shape (batch,), unbounded output
  7. ClassifierHead           — shape (batch, n_classes), logit output
  8. EarningsModel            — forward shapes, auto head-fix, parameter count
  9. build_model              — factory wiring, device placement
 10. save / load weights      — roundtrip, metadata preservation

Run with:
    python -m pytest tests/stress_test_architecture.py -v
"""

import os
import math
import tempfile
import pytest
import torch
import torch.nn as nn

# ── path setup ─────────────────────────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.architecture import (
    FeatureTokenizer,
    TransformerBlock,
    StructuredBranch,
    NLPBranch,
    CrossAttentionFusion,
    RegressionHead,
    ClassifierHead,
    EarningsModel,
    build_model,
    save_model_weights,
    load_model_weights,
)

# ── shared fixtures ─────────────────────────────────────────────────────────────
BATCH       = 8
N_STRUCT    = 120
N_NLP       = 125
EMBED_DIM   = 64
FUSION_DIM  = 128
N_HEADS     = 4
N_LAYERS    = 2


# ═══════════════════════════════════════════════════════════════════════════════
# 1. FeatureTokenizer
# ═══════════════════════════════════════════════════════════════════════════════

class TestFeatureTokenizer:

    def _make(self, n=10, d=32):
        return FeatureTokenizer(n_features=n, embed_dim=d)

    def test_output_shape(self):
        ft = self._make(10, 32)
        x  = torch.randn(BATCH, 10)
        out = ft(x)
        assert out.shape == (BATCH, 10, 32)

    def test_output_shape_large(self):
        ft  = self._make(N_STRUCT, EMBED_DIM)
        x   = torch.randn(BATCH, N_STRUCT)
        out = ft(x)
        assert out.shape == (BATCH, N_STRUCT, EMBED_DIM)

    def test_weight_shape(self):
        ft = self._make(10, 32)
        assert ft.weight.shape == (10, 32)
        assert ft.bias.shape   == (10, 32)

    def test_zero_input_returns_bias(self):
        ft  = self._make(5, 16)
        x   = torch.zeros(BATCH, 5)
        out = ft(x)
        # weight * 0 + bias = bias for every item in batch
        expected = ft.bias.unsqueeze(0).expand(BATCH, -1, -1)
        assert torch.allclose(out, expected)

    def test_ones_input(self):
        ft  = self._make(5, 16)
        x   = torch.ones(BATCH, 5)
        out = ft(x)
        expected = (ft.weight + ft.bias).unsqueeze(0).expand(BATCH, -1, -1)
        assert torch.allclose(out, expected)

    def test_gradients_flow(self):
        ft  = self._make(10, 32)
        x   = torch.randn(BATCH, 10, requires_grad=False)
        out = ft(x).sum()
        out.backward()
        assert ft.weight.grad is not None
        assert ft.bias.grad   is not None

    def test_batch_independence(self):
        """Each item in the batch should be processed identically."""
        ft  = self._make(5, 8)
        x1  = torch.randn(1, 5)
        x2  = torch.randn(1, 5)
        x   = torch.cat([x1, x2], dim=0)
        out = ft(x)
        assert torch.allclose(out[0], ft(x1)[0])
        assert torch.allclose(out[1], ft(x2)[0])

    def test_parameter_count(self):
        n, d = 10, 32
        ft   = self._make(n, d)
        n_params = sum(p.numel() for p in ft.parameters())
        assert n_params == 2 * n * d  # weight + bias


# ═══════════════════════════════════════════════════════════════════════════════
# 2. TransformerBlock
# ═══════════════════════════════════════════════════════════════════════════════

class TestTransformerBlock:

    def _make(self, d=64, h=4, drop=0.0):
        return TransformerBlock(embed_dim=d, n_heads=h, dropout=drop)

    def test_output_shape(self):
        block = self._make()
        x     = torch.randn(BATCH, N_STRUCT, 64)
        out   = block(x)
        assert out.shape == x.shape

    def test_single_token(self):
        block = self._make()
        x     = torch.randn(BATCH, 1, 64)
        out   = block(x)
        assert out.shape == (BATCH, 1, 64)

    def test_output_not_identical_to_input(self):
        """Block should transform the input."""
        block = self._make()
        block.eval()
        x = torch.randn(BATCH, 10, 64)
        with torch.no_grad():
            out = block(x)
        assert not torch.allclose(out, x)

    def test_eval_mode_deterministic(self):
        block = self._make(drop=0.5)
        block.eval()
        x = torch.randn(BATCH, 10, 64)
        with torch.no_grad():
            out1 = block(x)
            out2 = block(x)
        assert torch.allclose(out1, out2)

    def test_train_mode_stochastic_with_dropout(self):
        block = self._make(drop=0.9)
        block.train()
        x = torch.randn(BATCH, 10, 64)
        outs = set()
        for _ in range(10):
            outs.add(block(x).sum().item())
        assert len(outs) > 1, "High dropout should produce different outputs"

    def test_gradients_flow(self):
        block = self._make()
        x     = torch.randn(BATCH, 10, 64, requires_grad=True)
        out   = block(x).sum()
        out.backward()
        assert x.grad is not None

    def test_ffn_mult(self):
        """FFN hidden should be embed_dim * ffn_mult."""
        for mult in [2, 4, 8]:
            block = TransformerBlock(embed_dim=32, n_heads=4, ffn_mult=mult)
            ffn0  = block.ffn[0]  # first Linear
            assert ffn0.out_features == 32 * mult


# ═══════════════════════════════════════════════════════════════════════════════
# 3. StructuredBranch
# ═══════════════════════════════════════════════════════════════════════════════

class TestStructuredBranch:

    def _make(self, n=N_STRUCT, d=EMBED_DIM, layers=N_LAYERS, heads=N_HEADS):
        return StructuredBranch(
            n_features=n, embed_dim=d, n_layers=layers, n_heads=heads
        )

    def test_output_shape(self):
        sb  = self._make()
        x   = torch.randn(BATCH, N_STRUCT)
        out = sb(x)
        assert out.shape == (BATCH, EMBED_DIM)

    def test_output_dim_matches_embed_dim(self):
        for d in [32, 64, 128]:
            sb  = StructuredBranch(n_features=10, embed_dim=d, n_layers=1, n_heads=4)
            x   = torch.randn(BATCH, 10)
            assert sb(x).shape == (BATCH, d)

    def test_mean_pool_removes_token_dim(self):
        """Output should have 2 dims (batch, embed), not 3."""
        sb  = self._make()
        x   = torch.randn(BATCH, N_STRUCT)
        out = sb(x)
        assert out.dim() == 2

    def test_n_transformer_blocks(self):
        for n in [1, 2, 4]:
            sb = StructuredBranch(n_features=10, embed_dim=32, n_layers=n, n_heads=4)
            assert len(sb.transformer) == n

    def test_gradients_flow(self):
        sb  = self._make()
        x   = torch.randn(BATCH, N_STRUCT, requires_grad=True)
        out = sb(x).sum()
        out.backward()
        assert x.grad is not None

    def test_eval_deterministic(self):
        sb = self._make()
        sb.eval()
        x  = torch.randn(BATCH, N_STRUCT)
        with torch.no_grad():
            assert torch.allclose(sb(x), sb(x))


# ═══════════════════════════════════════════════════════════════════════════════
# 4. NLPBranch
# ═══════════════════════════════════════════════════════════════════════════════

class TestNLPBranch:

    def _make(self, n=N_NLP, h=256, drop=0.0):
        return NLPBranch(n_nlp_features=n, hidden_dim=h, dropout=drop)

    def test_output_shape(self):
        nb  = self._make()
        x   = torch.randn(BATCH, N_NLP)
        out = nb(x)
        assert out.shape == (BATCH, 256 // 2)

    def test_out_dim_attribute(self):
        nb = self._make(h=128)
        assert nb.out_dim == 64

    def test_out_dim_matches_output(self):
        nb  = self._make()
        x   = torch.randn(BATCH, N_NLP)
        out = nb(x)
        assert out.shape[-1] == nb.out_dim

    def test_various_hidden_dims(self):
        for h in [64, 128, 256]:
            nb  = NLPBranch(n_nlp_features=50, hidden_dim=h)
            x   = torch.randn(BATCH, 50)
            out = nb(x)
            assert out.shape == (BATCH, h // 2)
            assert nb.out_dim == h // 2

    def test_gradients_flow(self):
        nb  = self._make()
        x   = torch.randn(BATCH, N_NLP, requires_grad=True)
        nb(x).sum().backward()
        assert x.grad is not None

    def test_eval_deterministic(self):
        nb = self._make()
        nb.eval()
        x  = torch.randn(BATCH, N_NLP)
        with torch.no_grad():
            assert torch.allclose(nb(x), nb(x))


# ═══════════════════════════════════════════════════════════════════════════════
# 5. CrossAttentionFusion
# ═══════════════════════════════════════════════════════════════════════════════

class TestCrossAttentionFusion:

    def _make(self, s_dim=EMBED_DIM, n_dim=64, f_dim=FUSION_DIM, heads=4, drop=0.0):
        return CrossAttentionFusion(
            structured_dim=s_dim,
            nlp_dim=n_dim,
            fusion_dim=f_dim,
            n_heads=heads,
            dropout=drop,
        )

    def test_output_shape(self):
        fus = self._make()
        s   = torch.randn(BATCH, EMBED_DIM)
        n   = torch.randn(BATCH, 64)
        out = fus(s, n)
        assert out.shape == (BATCH, FUSION_DIM // 2)

    def test_out_dim_attribute(self):
        fus = self._make(f_dim=64)
        assert fus.out_dim == 32

    def test_out_dim_matches_output(self):
        fus = self._make()
        s   = torch.randn(BATCH, EMBED_DIM)
        n   = torch.randn(BATCH, 64)
        out = fus(s, n)
        assert out.shape[-1] == fus.out_dim

    def test_no_double_projection(self):
        """Verify that proj_structured is called exactly once per forward pass.
        The fix ensures we store s_proj and reuse it in the residual."""
        fus   = self._make()
        calls = []
        orig  = fus.proj_structured.forward

        def counting_forward(x):
            calls.append(1)
            return orig(x)

        fus.proj_structured.forward = counting_forward
        s = torch.randn(BATCH, EMBED_DIM)
        n = torch.randn(BATCH, 64)
        fus(s, n)
        assert len(calls) == 1, f"proj_structured called {len(calls)} times (expected 1)"

    def test_gradients_flow(self):
        fus = self._make()
        s   = torch.randn(BATCH, EMBED_DIM, requires_grad=True)
        n   = torch.randn(BATCH, 64, requires_grad=True)
        fus(s, n).sum().backward()
        assert s.grad is not None
        assert n.grad is not None

    def test_eval_deterministic(self):
        fus = self._make()
        fus.eval()
        s = torch.randn(BATCH, EMBED_DIM)
        n = torch.randn(BATCH, 64)
        with torch.no_grad():
            assert torch.allclose(fus(s, n), fus(s, n))

    def test_different_s_n_dims(self):
        """Should work with arbitrary structured/nlp dim combinations."""
        fus = CrossAttentionFusion(
            structured_dim=200, nlp_dim=100, fusion_dim=128, n_heads=4
        )
        s   = torch.randn(BATCH, 200)
        n   = torch.randn(BATCH, 100)
        out = fus(s, n)
        assert out.shape == (BATCH, 64)


# ═══════════════════════════════════════════════════════════════════════════════
# 6. RegressionHead
# ═══════════════════════════════════════════════════════════════════════════════

class TestRegressionHead:

    def test_output_shape(self):
        head = RegressionHead(in_dim=64)
        x    = torch.randn(BATCH, 64)
        out  = head(x)
        assert out.shape == (BATCH,)

    def test_no_trailing_dim(self):
        """squeeze(-1) must remove the last dim."""
        head = RegressionHead(in_dim=32)
        x    = torch.randn(BATCH, 32)
        assert head(x).dim() == 1

    def test_unbounded_output(self):
        """Regression output should not be clipped to [0,1] or similar."""
        head = RegressionHead(in_dim=32)
        head.eval()
        x = torch.randn(1000, 32) * 10
        with torch.no_grad():
            out = head(x)
        assert out.min().item() < -0.5 or out.max().item() > 0.5

    def test_gradients_flow(self):
        head = RegressionHead(in_dim=32)
        x    = torch.randn(BATCH, 32, requires_grad=True)
        head(x).sum().backward()
        assert x.grad is not None

    def test_various_in_dims(self):
        for d in [16, 64, 256]:
            head = RegressionHead(in_dim=d)
            x    = torch.randn(BATCH, d)
            assert head(x).shape == (BATCH,)


# ═══════════════════════════════════════════════════════════════════════════════
# 7. ClassifierHead
# ═══════════════════════════════════════════════════════════════════════════════

class TestClassifierHead:

    def test_output_shape_default(self):
        head = ClassifierHead(in_dim=64)
        x    = torch.randn(BATCH, 64)
        out  = head(x)
        assert out.shape == (BATCH, 3)

    def test_output_shape_custom_classes(self):
        head = ClassifierHead(in_dim=64, n_classes=5)
        x    = torch.randn(BATCH, 64)
        assert head(x).shape == (BATCH, 5)

    def test_raw_logits_not_softmax(self):
        """Output should be raw logits — sum != 1 per row."""
        head = ClassifierHead(in_dim=32)
        head.eval()
        x    = torch.randn(BATCH, 32)
        with torch.no_grad():
            out = head(x)
        row_sums = out.sum(dim=-1)
        assert not torch.allclose(row_sums, torch.ones(BATCH), atol=0.05), \
            "Output appears to be softmax probabilities, not logits"

    def test_gradients_flow(self):
        head = ClassifierHead(in_dim=32)
        x    = torch.randn(BATCH, 32, requires_grad=True)
        head(x).sum().backward()
        assert x.grad is not None


# ═══════════════════════════════════════════════════════════════════════════════
# 8. EarningsModel (full model)
# ═══════════════════════════════════════════════════════════════════════════════

class TestEarningsModel:

    def _make(self, **kwargs):
        defaults = dict(
            n_structured        = N_STRUCT,
            n_nlp               = N_NLP,
            embed_dim           = EMBED_DIM,
            n_layers            = N_LAYERS,
            n_heads             = N_HEADS,
            ffn_mult            = 2,
            fusion_dim          = FUSION_DIM,
            dropout_transformer = 0.0,
            dropout_fusion      = 0.0,
        )
        defaults.update(kwargs)
        return EarningsModel(**defaults)

    def test_forward_reg_shape(self):
        model = self._make()
        model.eval()
        s = torch.randn(BATCH, N_STRUCT)
        n = torch.randn(BATCH, N_NLP)
        with torch.no_grad():
            reg, cls = model(s, n)
        assert reg.shape == (BATCH,)

    def test_forward_cls_shape(self):
        model = self._make()
        model.eval()
        s = torch.randn(BATCH, N_STRUCT)
        n = torch.randn(BATCH, N_NLP)
        with torch.no_grad():
            reg, cls = model(s, n)
        assert cls.shape == (BATCH, 3)

    def test_forward_returns_tuple(self):
        model = self._make()
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(BATCH, N_STRUCT), torch.randn(BATCH, N_NLP))
        assert isinstance(out, tuple) and len(out) == 2

    def test_n_classes_custom(self):
        model = self._make(n_classes=5)
        model.eval()
        with torch.no_grad():
            _, cls = model(torch.randn(BATCH, N_STRUCT), torch.randn(BATCH, N_NLP))
        assert cls.shape == (BATCH, 5)

    def test_auto_head_fix_embed_dim_n_heads(self):
        """If embed_dim % n_heads != 0, model should auto-fix n_heads."""
        # embed_dim=64, n_heads=6: 64 % 6 != 0 — should auto-fix
        model = EarningsModel(
            n_structured=10, n_nlp=10,
            embed_dim=64, n_layers=1, n_heads=6,
        )
        # Model was created without error — auto-fix succeeded
        s = torch.randn(2, 10)
        n = torch.randn(2, 10)
        model.eval()
        with torch.no_grad():
            reg, cls = model(s, n)
        assert reg.shape == (2,)

    def test_fusion_dim_adjustment(self):
        """fusion_dim not divisible by 4 should be auto-rounded down."""
        model = EarningsModel(
            n_structured=10, n_nlp=10,
            embed_dim=32, n_layers=1, n_heads=4,
            fusion_dim=130,   # not divisible by 4 → adjusted to 128
        )
        s = torch.randn(2, 10)
        n = torch.randn(2, 10)
        model.eval()
        with torch.no_grad():
            reg, cls = model(s, n)
        assert reg.shape == (2,)

    def test_positive_parameter_count(self):
        model = self._make()
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n_params > 0

    def test_n_structured_n_nlp_stored(self):
        model = self._make()
        assert model.n_structured == N_STRUCT
        assert model.n_nlp        == N_NLP

    def test_gradients_flow_through_full_model(self):
        model = self._make()
        s = torch.randn(BATCH, N_STRUCT, requires_grad=True)
        n = torch.randn(BATCH, N_NLP,    requires_grad=True)
        reg, cls = model(s, n)
        (reg.sum() + cls.sum()).backward()
        assert s.grad is not None
        assert n.grad is not None

    def test_batch_size_one(self):
        model = self._make()
        model.eval()
        s = torch.randn(1, N_STRUCT)
        n = torch.randn(1, N_NLP)
        with torch.no_grad():
            reg, cls = model(s, n)
        assert reg.shape == (1,)
        assert cls.shape == (1, 3)

    def test_eval_mode_deterministic(self):
        model = self._make()
        model.eval()
        s = torch.randn(BATCH, N_STRUCT)
        n = torch.randn(BATCH, N_NLP)
        with torch.no_grad():
            out1 = model(s, n)
            out2 = model(s, n)
        assert torch.allclose(out1[0], out2[0])
        assert torch.allclose(out1[1], out2[1])


# ═══════════════════════════════════════════════════════════════════════════════
# 9. build_model factory
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuildModel:

    def _cfg(self, **overrides):
        base = dict(
            embed_dim            = EMBED_DIM,
            n_transformer_layers = N_LAYERS,
            n_attention_heads    = N_HEADS,
            ffn_dim_multiplier   = 2,
            fusion_hidden_dim    = FUSION_DIM,
            dropout_transformer  = 0.0,
            dropout_fusion       = 0.0,
        )
        base.update(overrides)
        return base

    def test_returns_earnings_model(self):
        model = build_model(N_STRUCT, N_NLP, self._cfg(), device="cpu")
        assert isinstance(model, EarningsModel)

    def test_n_structured_n_nlp_wired(self):
        model = build_model(N_STRUCT, N_NLP, self._cfg(), device="cpu")
        assert model.n_structured == N_STRUCT
        assert model.n_nlp        == N_NLP

    def test_forward_pass_after_build(self):
        model = build_model(N_STRUCT, N_NLP, self._cfg(), device="cpu")
        model.eval()
        s = torch.randn(BATCH, N_STRUCT)
        n = torch.randn(BATCH, N_NLP)
        with torch.no_grad():
            reg, cls = model(s, n)
        assert reg.shape == (BATCH,)
        assert cls.shape == (BATCH, 3)

    def test_empty_config_uses_defaults(self):
        """build_model with {} should use EarningsModel defaults."""
        model = build_model(10, 10, {}, device="cpu")
        assert isinstance(model, EarningsModel)

    def test_device_cpu(self):
        model = build_model(10, 10, {}, device="cpu")
        for p in model.parameters():
            assert p.device.type == "cpu"

    @pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
    def test_device_mps(self):
        model = build_model(10, 10, {}, device="mps")
        for p in model.parameters():
            assert p.device.type == "mps"


# ═══════════════════════════════════════════════════════════════════════════════
# 10. save / load weights
# ═══════════════════════════════════════════════════════════════════════════════

class TestSaveLoadWeights:

    def _small_model(self):
        return EarningsModel(
            n_structured=10, n_nlp=10,
            embed_dim=32, n_layers=1, n_heads=4,
            ffn_mult=2, fusion_dim=32,
            dropout_transformer=0.0, dropout_fusion=0.0,
        )

    def test_roundtrip_weights(self):
        model_a = self._small_model()
        model_b = self._small_model()

        # Make sure they start different
        s = torch.randn(2, 10)
        n = torch.randn(2, 10)
        model_a.eval(); model_b.eval()
        with torch.no_grad():
            out_a = model_a(s, n)[0]
            out_b = model_b(s, n)[0]
        # They may coincidentally match; just continue

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            save_model_weights(model_a, path)
            model_b = load_model_weights(model_b, path, device="cpu")

            with torch.no_grad():
                out_a2 = model_a(s, n)[0]
                out_b2 = model_b(s, n)[0]
            assert torch.allclose(out_a2, out_b2), "Weights did not load correctly"
        finally:
            os.unlink(path)

    def test_metadata_preserved(self):
        model = self._small_model()
        meta  = {"val_ic": 0.12, "epoch": 5, "config": {"embed_dim": 32}}
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            save_model_weights(model, path, metadata=meta)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            assert checkpoint["metadata"]["val_ic"] == 0.12
            assert checkpoint["metadata"]["epoch"]  == 5
        finally:
            os.unlink(path)

    def test_save_no_metadata(self):
        """Saving with no metadata should store empty dict."""
        model = self._small_model()
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            save_model_weights(model, path)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            assert checkpoint["metadata"] == {}
        finally:
            os.unlink(path)

    def test_checkpoint_has_model_state_dict_key(self):
        model = self._small_model()
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            save_model_weights(model, path)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            assert "model_state_dict" in checkpoint
        finally:
            os.unlink(path)

    def test_cross_device_load(self):
        """Loading a CPU-saved checkpoint with map_location should not error."""
        model = self._small_model()
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            save_model_weights(model, path)
            loaded = self._small_model()
            load_model_weights(loaded, path, device="cpu")
        finally:
            os.unlink(path)


# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
