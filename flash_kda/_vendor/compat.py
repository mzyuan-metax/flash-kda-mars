# Compatibility shims for vendored flash-linear-attention (fla) kernel sources.
#
# The vendored kernels originate from fla (MIT license, see LICENSE note in
# the tree root). Upstream fla modules pull in a heavy dependency graph
# (fla.utils and friends). Following the flash-prefill-mars precedent, the
# few symbols actually needed by the fused-recurrent KDA path are inlined
# here so this package is fully self-contained.

import functools


def input_guard(fn):
    """Lightweight stand-in for ``fla.utils.input_guard``.

    Upstream validates/normalizes tensor inputs (contiguity, dtype
    consistency). The public ``flash_kda.fwd`` entry point performs its own
    input validation and contiguity normalization, so this wrapper is a
    pass-through here.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


# Capability flags consumed by the vendored modules.
# Mars X201 / HTHPCC stack: no tl.gather support assumption; not an NVIDIA
# target (softplus uses the pure-triton fallback instead of PTX asm).
IS_GATHER_SUPPORTED = False
IS_NVIDIA = False
IS_AMD = False
IS_TF32_SUPPORTED = False