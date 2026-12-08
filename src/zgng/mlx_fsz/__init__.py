"""MLX port of the Fisher spectral-zeta transformer stack."""

from .model import FSZTransformerMLX, cross_entropy_loss
from .fisher import (compute_joint_head_fisher, greedy_schur_pruning,
                     iterative_schur_pruning, evaluate_lm, kl_offdiag_ratio)
from .kfac import KFACZetaMLX
from .train import train_lm, evaluate_quick

__all__ = [
    "FSZTransformerMLX", "cross_entropy_loss", "compute_joint_head_fisher",
    "greedy_schur_pruning", "iterative_schur_pruning", "evaluate_lm",
    "kl_offdiag_ratio", "KFACZetaMLX", "train_lm", "evaluate_quick",
]
