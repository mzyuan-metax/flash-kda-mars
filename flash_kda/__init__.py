"""FlashKDA forward — Kimi Delta Attention (KDA) fused forward kernel.

Mars X201 / HTHPCC (hpcc/mars) stack port.

API contract mirrors the reference ``flash_kda`` wheel: ``fwd`` writes the
output in place and optionally consumes/produces recurrent states; the KDA
gate (``A_log``/``dt_bias``/``lower_bound``), q/k L2 normalization and beta
sigmoid are fused inside the kernel path.

Implementation: Triton fused-recurrent kernel vendored from
flash-linear-attention (MIT), adapted for the hcTriton Mars backend.
"""

__version__ = "0.0.1"

import torch

from . import _impl


def fwd(q, k, v, g, beta, scale, out, A_log, dt_bias, lower_bound,
        initial_state=None, final_state=None, cu_seqlens=None, workspace=None):
    """FlashKDA forward (Flash Kimi Delta Attention).

    Args:
        q (torch.Tensor): Query, bf16, shape ``[B, T, H, K]``.
        k (torch.Tensor): Key, bf16, shape ``[B, T, H, K]``.
        v (torch.Tensor): Value, bf16, shape ``[B, T, H, V]``.
        g (torch.Tensor): Gate before activation, bf16, shape ``[B, T, H, K]``.
        beta (torch.Tensor): Beta logits (pre-activation; sigmoid is applied
            internally), bf16, shape ``[B, T, H]``.
        scale (float): Scaling factor. ``None`` defaults to ``K ** -0.5``.
        out (torch.Tensor): Output buffer, bf16, shape ``[B, T, H, V]``. Written
            in place.
        A_log (torch.Tensor): Log-gate parameter, fp32, shape ``[H]``.
        dt_bias (torch.Tensor): Gate bias, fp32, shape ``[H, K]``.
        lower_bound (float): Gate lower bound, expected in ``[-5.0, 0]``.
            ``None`` selects the unbounded gate form
            ``-exp(A_log) * softplus(g + dt_bias)``.
        initial_state (torch.Tensor, optional): Initial recurrent state, bf16
            or fp32. Shape ``[N, H, V, K]`` (``N = B``, or the number of
            sequences in varlen mode). ``None`` means start from zero.
        final_state (torch.Tensor, optional): Output buffer for the final
            recurrent state. Same dtype/shape rules as ``initial_state``.
        cu_seqlens (torch.Tensor, optional): Cumulative sequence lengths,
            int64, shape ``[N+1]``. When provided, ``B`` must be 1.
        workspace (torch.Tensor, optional): Accepted for API compatibility;
            the Triton implementation requires no workspace.

    Notes:
        * Currently requires ``K = V = 128`` and ``H_v = H`` (no GVA).
        * All input tensors must be contiguous and have the dtypes listed
          above.
    """
    _impl.validate_inputs(q, k, v, g, beta, A_log, dt_bias,
                          initial_state, final_state, cu_seqlens)

    if scale is None:
        scale = q.shape[-1] ** -0.5

    if workspace is None:
        workspace = torch.empty(get_workspace_size(q.shape[0] * q.shape[1],
                                                   q.shape[2],
                                                   (cu_seqlens.numel() - 1)
                                                   if cu_seqlens is not None
                                                   else q.shape[0]),
                                dtype=torch.uint8, device=q.device)

    _impl.fwd(q, k, v, g, beta, float(scale), out, A_log, dt_bias, lower_bound,
              initial_state=initial_state, final_state=final_state,
              cu_seqlens=cu_seqlens)
    return out


def get_workspace_size(T_total, H, N):
    """Workspace byte count. The Triton fused-recurrent implementation needs
    no global workspace; kept for API compatibility."""
    return 0