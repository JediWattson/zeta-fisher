"""Fisher Spectral-Zeta Gated Transformer research package."""

from .spectral_head_fisher import HeadSpectralFisherGate
from .model import FSZTransformer, FSZTransformerConfig

__all__ = [
    "FSZTransformer",
    "FSZTransformerConfig",
    "HeadSpectralFisherGate",
]
