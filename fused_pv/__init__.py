"""Fused unsharded two-channel inference operators."""

def fused_lookup(*args, **kwargs):
    from .lookup import fused_lookup as forward
    return forward(*args, **kwargs)
