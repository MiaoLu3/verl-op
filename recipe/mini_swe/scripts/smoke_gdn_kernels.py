"""Verify ``flash-linear-attention`` (fla) + ``causal-conv1d`` Triton/CUDA
kernels load and run on this GPU/torch combo.

Three checks:

1. ``transformers.utils.import_utils.is_flash_linear_attention_available()``
   and ``is_causal_conv1d_available()`` must both return ``True``. These
   guard the fast-path branches in
   ``transformers/models/qwen3_5/modeling_qwen3_5.py``.
2. Tiny forward pass through ``fla.ops.gated_delta_rule.chunk_gated_delta_rule``
   and ``causal_conv1d.causal_conv1d_fn`` to confirm the Triton / CUDA
   kernels actually launch + produce finite output.
3. Construct a real ``Qwen3_5GatedDeltaNet`` layer (the in-Qwen3.5 GDN
   block) on GPU, push a token sequence through, and check that the
   output shape + dtype + finiteness are correct. Inspect ``layer.*``
   attributes to confirm it bound the fast-path kernels rather than the
   ``torch_*`` fallbacks.
"""

from __future__ import annotations

import sys
import time
import traceback

import torch


def step(name: str):
    def _decorator(fn):
        def _wrapped(*a, **kw):
            print(f"\n--- {name} ---", flush=True)
            t0 = time.time()
            try:
                fn(*a, **kw)
            except Exception:
                print(f"  FAIL ({time.time() - t0:.2f}s)", flush=True)
                traceback.print_exc()
                return False
            print(f"  PASS ({time.time() - t0:.2f}s)", flush=True)
            return True

        return _wrapped

    return _decorator


@step("env / torch")
def check_env():
    print(f"  python:   {sys.version.split()[0]}")
    print(f"  torch:    {torch.__version__}  cuda={torch.version.cuda}")
    print(f"  cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU:      {torch.cuda.get_device_name(0)}")
        print(f"  capability: {torch.cuda.get_device_capability(0)}")
    assert torch.cuda.is_available(), "no CUDA — run on a GPU node"


@step("transformers detection flags")
def check_detection():
    from transformers.utils.import_utils import (
        is_causal_conv1d_available,
        is_flash_linear_attention_available,
    )

    fla_ok = is_flash_linear_attention_available()
    cc_ok = is_causal_conv1d_available()
    print(f"  is_flash_linear_attention_available: {fla_ok}")
    print(f"  is_causal_conv1d_available:          {cc_ok}")
    assert fla_ok, "fla not detected — Qwen3.5 GDN will fall back to torch_*"
    assert cc_ok, "causal_conv1d not detected — Qwen3.5 conv1d will fall back to torch_*"


@step("fla.chunk_gated_delta_rule kernel launch")
def check_fla_kernel():
    """Smoke the chunk_gated_delta_rule Triton kernel on tiny inputs.

    Signature (per fla 0.5.0):
        chunk_gated_delta_rule(q, k, v, g, beta, *, scale=None, ...)
        — q,k: [B, H, T, K], v: [B, H, T, V], g,beta: [B, H, T]
    Returns (o, last_recurrent_state). We only check that ``o`` is
    finite-valued and has the expected shape.
    """
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    B, T, H, K, V = 1, 64, 4, 32, 32
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, K, device=dev, dtype=dtype)
    k = torch.randn(B, T, H, K, device=dev, dtype=dtype)
    v = torch.randn(B, T, H, V, device=dev, dtype=dtype)
    g = torch.randn(B, T, H, device=dev, dtype=torch.float32).sigmoid().log()
    beta = torch.rand(B, T, H, device=dev, dtype=torch.float32)
    o, state = chunk_gated_delta_rule(
        q, k, v, g, beta, output_final_state=True
    )
    print(f"  o.shape={tuple(o.shape)} dtype={o.dtype} finite={torch.isfinite(o).all().item()}")
    print(f"  state.shape={tuple(state.shape)} dtype={state.dtype}")
    assert o.shape == (B, T, H, V)
    assert torch.isfinite(o).all()


@step("causal_conv1d.causal_conv1d_fn kernel launch")
def check_conv1d_kernel():
    from causal_conv1d import causal_conv1d_fn

    B, D, T, W = 2, 16, 64, 4
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    x = torch.randn(B, D, T, device=dev, dtype=dtype)
    weight = torch.randn(D, W, device=dev, dtype=dtype)
    bias = torch.zeros(D, device=dev, dtype=dtype)
    y = causal_conv1d_fn(x, weight, bias=bias, activation="silu")
    print(f"  y.shape={tuple(y.shape)} dtype={y.dtype} finite={torch.isfinite(y).all().item()}")
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


@step("Qwen3_5GatedDeltaNet end-to-end")
def check_gdn_layer():
    """Instantiate a real GDN layer with sane config, run a forward, then
    inspect bound kernels to confirm the fast path won.
    """
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5GatedDeltaNet,
        torch_causal_conv1d_update,
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

    # Qwen3.5 is a VLM. Top-level ``Qwen3_5Config`` carries ``text_config``
    # + ``vision_config`` sub-configs; the ``linear_*`` GDN dims live on
    # ``text_config``. ``Qwen3_5GatedDeltaNet`` expects to be passed the
    # text sub-config, not the top-level multimodal config.
    top = AutoConfig.from_pretrained("Qwen/Qwen3.5-4B", trust_remote_code=False)
    cfg = top.text_config
    print(
        f"  cfg.linear_num_value_heads={cfg.linear_num_value_heads}  "
        f"linear_num_key_heads={cfg.linear_num_key_heads}  "
        f"linear_key_head_dim={cfg.linear_key_head_dim}  "
        f"linear_value_head_dim={cfg.linear_value_head_dim}  "
        f"linear_conv_kernel_dim={cfg.linear_conv_kernel_dim}"
    )

    layer = Qwen3_5GatedDeltaNet(cfg, layer_idx=0).cuda().to(torch.bfloat16)

    # Confirm the layer bound fast kernels (the real ones, not torch_*).
    bound_chunk = layer.chunk_gated_delta_rule
    bound_recurrent = layer.recurrent_gated_delta_rule
    bound_conv_fn = layer.causal_conv1d_fn
    bound_conv_upd = layer.causal_conv1d_update
    print(f"  chunk_gated_delta_rule bound: {bound_chunk.__module__}.{bound_chunk.__name__}")
    print(f"  recurrent_gated_delta_rule bound: {bound_recurrent.__module__}.{bound_recurrent.__name__}")
    print(f"  causal_conv1d_fn bound: {None if bound_conv_fn is None else f'{bound_conv_fn.__module__}.{bound_conv_fn.__name__}'}")
    print(f"  causal_conv1d_update bound: {bound_conv_upd.__module__}.{bound_conv_upd.__name__}")
    assert bound_chunk is not torch_chunk_gated_delta_rule, "fla chunk fast path NOT bound"
    assert bound_recurrent is not torch_recurrent_gated_delta_rule, "fla recurrent fast path NOT bound"
    assert bound_conv_upd is not torch_causal_conv1d_update, "causal_conv1d_update fast path NOT bound"
    assert bound_conv_fn is not None, "causal_conv1d_fn was None — module not loaded"

    B, T = 1, 32
    h = torch.randn(B, T, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        out = layer(hidden_states=h, cache_params=None, attention_mask=None)
    if isinstance(out, tuple):
        out = out[0]
    print(f"  out.shape={tuple(out.shape)} dtype={out.dtype} finite={torch.isfinite(out).all().item()}")
    assert out.shape == h.shape
    assert torch.isfinite(out).all()


def main() -> int:
    results = [
        check_env(),
        check_detection(),
        check_fla_kernel(),
        check_conv1d_kernel(),
        check_gdn_layer(),
    ]
    passed = sum(1 for r in results if r)
    print(f"\n========== summary ==========")
    print(f"  {passed}/{len(results)} checks passed", flush=True)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
