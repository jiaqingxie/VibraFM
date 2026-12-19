"""VibraFM: Physics-guided Spectral-Fourier model for sim-to-real vibrational spectroscopy."""
from .metrics import (
    norm01_np,
    optimal_peak_matching_f1,
    peak_region_r2,
    per_sample_spectral_metrics,
    summarize_metrics,
)
from .model import (
    PHYS_ROPE_SCALE_CM1,
    CrossGridDecoderBlock,
    SFDiTBlock,
    SpectralFourierBranch1D,
    VibraFM,
    VibraTransV3,
    build_physical_rope_cache,
    composite_spectral_loss_v3,
    count_parameters,
    default_wavenumbers,
)
from .physics_aug import apply_phys_aug_gpu
from .uncertainty import (
    compute_fixed_point_uncertainty,
    confidence_gate_weight,
    pointwise_conformal_envelope,
    split_conformal_mae,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "PHYS_ROPE_SCALE_CM1",
    "VibraFM",
    "VibraTransV3",
    "SFDiTBlock",
    "CrossGridDecoderBlock",
    "SpectralFourierBranch1D",
    "build_physical_rope_cache",
    "composite_spectral_loss_v3",
    "count_parameters",
    "default_wavenumbers",
    "apply_phys_aug_gpu",
    "norm01_np",
    "peak_region_r2",
    "per_sample_spectral_metrics",
    "summarize_metrics",
    "optimal_peak_matching_f1",
    "compute_fixed_point_uncertainty",
    "split_conformal_mae",
    "pointwise_conformal_envelope",
    "confidence_gate_weight",
]
