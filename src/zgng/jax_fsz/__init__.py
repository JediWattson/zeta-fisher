"""JAX/TPU port of the Fisher Spectral-Zeta (K-FAC) transformer stack."""

from .kfac import (
    KFACConfig,
    KFACState,
    apply_adamw_step,
    apply_kfac_step,
    init_adamw_state,
    init_kfac_state,
    refresh_preconditioners,
    should_refresh_eigs,
    update_cov_ema,
)
from .model import (
    PRESETS,
    ModelConfig,
    count_params,
    cross_entropy_loss,
    forward,
    generate,
    init_params,
    make_dummy_g,
)

__all__ = [
    "KFACConfig",
    "KFACState",
    "ModelConfig",
    "PRESETS",
    "apply_adamw_step",
    "apply_kfac_step",
    "count_params",
    "cross_entropy_loss",
    "forward",
    "generate",
    "init_adamw_state",
    "init_kfac_state",
    "init_params",
    "make_dummy_g",
    "refresh_preconditioners",
    "should_refresh_eigs",
    "update_cov_ema",
]
