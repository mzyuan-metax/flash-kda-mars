"""Implementation of ``flash_kda.fwd`` on the Mars X201 / HTHPCC stack.

The compute path is the fla fused-recurrent KDA Triton kernel (vendored under
``flash_kda/_vendor/``), which computes the token-level delta-rule recurrence
in fp32 state with q/k L2 normalization and the KDA gate fused inside the
kernel. Beta sigmoid is applied on the host before launch (the reference
native kernel fuses it; the numerical difference is at bf16 noise level).
"""

import torch

from ._vendor.fused_recurrent import fused_recurrent_kda_fwd


def validate_inputs(q, k, v, g, beta, A_log, dt_bias,
                    initial_state=None, final_state=None, cu_seqlens=None):
    B, T, H, K = q.shape
    V = v.shape[-1]
    HV = v.shape[2]

    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4 or g.dim() != 4:
        raise ValueError("q/k/v/g must be 4D tensors [B, T, H, D]")
    if K != 128 or V != 128:
        raise ValueError(f"requires K = V = 128, got K={K}, V={V}")
    if HV != H:
        raise ValueError(f"GVA is not supported (H_v={HV} != H={H})")
    if k.shape != q.shape or g.shape != q.shape or v.shape[2] != HV:
        raise ValueError("shape mismatch among q/k/v/g")
    if beta.shape != (B, T, H):
        raise ValueError(f"beta must be [B, T, H], got {tuple(beta.shape)}")
    if A_log.shape != (H,):
        raise ValueError(f"A_log must be [H], got {tuple(A_log.shape)}")
    if dt_bias.shape != (H, K):
        raise ValueError(f"dt_bias must be [H, K], got {tuple(dt_bias.shape)}")
    for name, t, dt in (("q", q, torch.bfloat16), ("k", k, torch.bfloat16),
                        ("v", v, torch.bfloat16), ("g", g, torch.bfloat16),
                        ("beta", beta, torch.bfloat16),
                        ("A_log", A_log, torch.float32),
                        ("dt_bias", dt_bias, torch.float32)):
        if t.dtype != dt:
            raise ValueError(f"{name} must be {dt}, got {t.dtype}")
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if cu_seqlens is not None:
        if B != 1:
            raise ValueError(f"B must be 1 when cu_seqlens is provided, got B={B}")
        if cu_seqlens.dtype != torch.long:
            raise ValueError("cu_seqlens must be int64")
    N = (cu_seqlens.numel() - 1) if cu_seqlens is not None else B
    for name, st in (("initial_state", initial_state), ("final_state", final_state)):
        if st is None:
            continue
        if st.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"{name} must be bf16 or fp32, got {st.dtype}")
        if st.shape != (N, H, V, K):
            raise ValueError(f"{name} must be [N, H, V, K] = [{N}, {H}, {V}, {K}], "
                             f"got {tuple(st.shape)}")


def fwd(q, k, v, g, beta, scale, out, A_log, dt_bias, lower_bound,
        initial_state=None, final_state=None, cu_seqlens=None):
    # beta activation (reference kernel fuses sigmoid internally)
    beta_act = torch.sigmoid(beta.to(torch.float32)).to(beta.dtype)

    _, fs = fused_recurrent_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta_act,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        inplace_final_state=False,
        output_final_state=final_state is not None,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=lower_bound,
        out=out,
        cu_seqlens=cu_seqlens,
        transpose_state_layout=True,
    )
    if final_state is not None and fs is not None:
        final_state.copy_(fs.to(final_state.dtype))
    return out