"""Pure-torch reference for the FlashKDA forward (Kimi Delta Attention).

Adapted from the upstream FlashKDA test reference (tests/torch_ref.py,
MoonshotAI/FlashKDA). Differences vs upstream:

* Upstream builds a CUDA sigmoid extension with inline PTX (``ex2.approx.ftz``
  / ``rcp.approx.ftz``) to mirror the native kernel's approximate sigmoid
  bit-for-bit. That extension cannot compile on the Mars X201 / HTHPCC
  toolchain (fp32 asm register constraints are unsupported), so this version
  uses ``torch.sigmoid`` in fp32. The resulting reference is *more* accurate
  than the kernel path; comparisons are tolerance-based, not bit-exact.
* ``torch.mm(..., out_dtype=fp32)`` calls are rewritten as explicit fp32
  matmuls for portability.

The algorithm itself (chunked delta rule with 16-token chunks, fp32 forward
substitution + bf16 HMMA-merge triangular inverse, fp32 state carry) follows
upstream.
"""

import torch

LOG2E = 1.4426950408889634


def sigmoid_fp32(x):
    """fp32 sigmoid (replaces upstream's approximate-ex2/rcp CUDA extension)."""
    return torch.sigmoid(x.to(torch.float32))


def fp32_ex2_ftz(x):
    if x.dtype == torch.float16:
        x = x.to(torch.float32)
    ret = torch.special.exp2(x)
    ret = torch.where(ret.abs() < torch.finfo(torch.float32).tiny, torch.zeros_like(ret), ret)
    return ret


def fp32_fma(c, a, b):
    assert c.dtype == torch.float32
    assert a.dtype == torch.float32
    assert b.dtype == torch.float32
    return (c.to(torch.float64) + a.to(torch.float64) * b.to(torch.float64)).to(torch.float32)


def l2_normalize_kernel_match(x):
    """L2 normalize matching the kernel's warp-shuffle tree reduction with FMA.
    x: [..., D] bf16, D must be 128.
    """
    x_f32 = x.float()
    groups = x_f32.reshape(*x_f32.shape[:-1], 16, 8)

    partials = torch.zeros(*x_f32.shape[:-1], 16, dtype=torch.float32, device=x.device)
    for i in range(8):
        partials = fp32_fma(partials, groups[..., i], groups[..., i])

    for offset in [8, 4, 2, 1]:
        indices = torch.arange(16, device=x.device) ^ offset
        partials = partials + partials[..., indices]

    inv_norm = torch.rsqrt(partials[..., 0:1] + 1e-6)
    return x_f32 * inv_norm


def inv_fwd_subst_16(L):
    """(I + L)^-1 for strictly-lower fp32 L [16, 16] or [N, 16, 16], bf16 out."""
    squeeze = L.dim() == 2
    if squeeze:
        L = L.unsqueeze(0)
    n = L.shape[0]
    device = L.device
    seed = L

    inv8 = torch.cat([seed[..., :8, :8], seed[..., 8:, 8:]], dim=0)
    idx8 = torch.arange(8, device=device)
    inv8[:, idx8, idx8] = 1.0
    for s in range(7):
        row_scale = -inv8[:, :, s]
        for p in range(s):
            inv8[:, s + 1:, p] = fp32_fma(
                inv8[:, s + 1:, p], row_scale[:, s + 1:], inv8[:, s, p:p + 1])
        inv8[:, s + 1:, s] = row_scale[:, s + 1:]

    P = torch.zeros(n, 16, 16, dtype=torch.bfloat16, device=device)
    P[:, :8, :8] = inv8[:n].to(torch.bfloat16)
    P[:, 8:, 8:] = inv8[n:].to(torch.bfloat16)
    M = torch.zeros_like(P)
    M[:, 8:, :8] = seed[..., 8:, :8].to(torch.bfloat16)
    INV = torch.empty_like(P)
    for b in range(n):
        dc = torch.mm(P[b].float(), M[b].float())
        o = torch.mm((-dc).to(torch.bfloat16).float(), P[b].float())
        INV[b] = P[b] + o.to(torch.bfloat16)
    return INV.squeeze(0) if squeeze else INV


def torch_ref(q, k, v, g, beta, scale, out, A_log, dt_bias, lower_bound,
              initial_state=None, final_state=None, cu_seqlens=None):
    """Torch reference, supports both fixed-length and variable-length sequences.

    Input: [B, T, H, D] (4D). B must be 1 when cu_seqlens is provided.

    initial_state/final_state can be:
      - None: no state (zero-init / skip store)
      - bf16 or fp32 tensor: [N, H, D, D]
    """
    assert q.dim() == 4, f"Expected 4D input [B, T, H, D], got {q.dim()}D"
    B = q.shape[0]
    if cu_seqlens is not None:
        assert B == 1, f"B must be 1 when cu_seqlens is provided, got B={B}"
    q = q.reshape(-1, *q.shape[2:])
    k = k.reshape(-1, *k.shape[2:])
    v = v.reshape(-1, *v.shape[2:])
    g = g.reshape(-1, *g.shape[2:])
    beta = beta.reshape(-1, *beta.shape[2:])
    out = out.reshape(-1, *out.shape[2:])
    if B > 1:
        T_seq = q.shape[0] // B
        cu_seqlens = torch.arange(0, B * T_seq + 1, T_seq, dtype=torch.long, device=q.device)
    _, H, D = q.shape
    CHUNK = 16
    device = q.device
    output_scale = torch.tensor(scale, dtype=torch.float32, device=device)

    q = l2_normalize_kernel_match(q)
    k = l2_normalize_kernel_match(k)

    if A_log is not None:
        assert dt_bias is not None
        assert A_log.dtype == torch.float32
        assert g.dtype == torch.bfloat16
        assert dt_bias.dtype == torch.float32
        g = g.to(torch.float32) + dt_bias.unsqueeze(0)
        a_log_exp = fp32_ex2_ftz(A_log * LOG2E).unsqueeze(0).unsqueeze(-1)
        scale_g = lower_bound * LOG2E
        g = scale_g * sigmoid_fp32(a_log_exp * g)

    if cu_seqlens is None:
        T = q.shape[0]
        cu_seqlens = torch.tensor([0, T], dtype=torch.long, device=device)

    N = len(cu_seqlens) - 1

    if initial_state is not None:
        work_state = initial_state.to(torch.float32).clone()
    else:
        work_state = torch.zeros(N, H, D, D, dtype=torch.float32, device=device)

    for seq_idx in range(N):
        bos = cu_seqlens[seq_idx].item()
        eos = cu_seqlens[seq_idx + 1].item()
        seq_len = eos - bos
        n_chunks = (seq_len + CHUNK - 1) // CHUNK

        for chunk_idx in range(n_chunks):
            t0 = bos + chunk_idx * CHUNK
            actual_len = min(CHUNK, eos - t0)

            for h in range(H):
                g_chunk = torch.zeros(CHUNK, D, dtype=g.dtype, device=device)
                q_chunk = torch.zeros(CHUNK, D, dtype=q.dtype, device=device)
                k_chunk = torch.zeros(CHUNK, D, dtype=k.dtype, device=device)
                v_chunk = torch.zeros(CHUNK, D, dtype=v.dtype, device=device)
                beta_chunk = torch.zeros(CHUNK, dtype=beta.dtype, device=device)

                g_chunk[:actual_len] = g[t0:t0 + actual_len, h, :]
                q_chunk[:actual_len] = q[t0:t0 + actual_len, h, :]
                k_chunk[:actual_len] = k[t0:t0 + actual_len, h, :]
                v_chunk[:actual_len] = v[t0:t0 + actual_len, h, :]
                beta_chunk[:actual_len] = beta[t0:t0 + actual_len, h]

                g_cumsum = g_chunk.cumsum(dim=0)
                g_total = g_cumsum[-1:]
                decay = fp32_ex2_ftz(g_cumsum)
                k_decayed = (k_chunk * decay).to(torch.bfloat16)
                q_decayed = (q_chunk * decay * output_scale).to(torch.bfloat16)
                k_inv_fp32 = k_chunk * fp32_ex2_ftz(-g_cumsum)
                k_inv = k_inv_fp32.to(torch.bfloat16)
                k_restored = (k_inv_fp32 * fp32_ex2_ftz(g_total)).to(torch.bfloat16)
                L = torch.mm(k_decayed.float(), k_inv.t().float())
                Mqk = torch.matmul(q_decayed.float(), k_inv.t().float())

                beta_activated = sigmoid_fp32(beta_chunk.to(torch.float32))
                L = torch.tril(L, diagonal=-1) * beta_activated.unsqueeze(-1)
                Mqk = torch.tril(Mqk)

                INV = inv_fwd_subst_16(L)

                state_slice = work_state[seq_idx, h]
                state_bf16 = state_slice.to(torch.bfloat16)
                residual = v_chunk.float() - torch.mm(k_decayed.float(), state_bf16.t().float())
                v_chunk = (residual * beta_activated.unsqueeze(-1)).to(torch.bfloat16)

                U = torch.matmul(INV.float(), v_chunk.float())
                _out = torch.mm(
                    torch.cat([q_decayed.float(), Mqk.float()], dim=1),
                    torch.cat([state_bf16.t().float(), U], dim=0),
                )

                delta_s = torch.mm(k_restored.t().float(), U.float())

                g_total_exp = fp32_ex2_ftz(g_total)
                g_total_exp = g_total_exp.squeeze(0).unsqueeze(-1)
                work_state[seq_idx, h] = fp32_fma(delta_s, state_slice.t(), g_total_exp).t()

                out[t0:t0 + actual_len, h] = _out[:actual_len].to(out.dtype)

    if final_state is not None:
        final_state.copy_(work_state)