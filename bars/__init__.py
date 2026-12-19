"""BARS: Bounded Anisotropic Replay with Shrinkage for exemplar-free TSCIL."""

from .backbones import CfC64Backbone, CNN1D64Backbone, extract_latent, train_task1_encoder
from .bars import (
    build_replay_batches,
    fit_fecam_stats,
    fit_fetril_ridge,
    fit_weighted_ridge,
    nearest_source_class,
    predict_ridge,
    score_diag_gnb,
    score_fecam,
    tukey_transform,
)
from .descriptors import (
    cwru_descriptors,
    extract_descriptors,
    fit_descriptor_norm,
    normalize_descriptors,
    uci_har_descriptors,
    uwave_descriptors,
    wisdm_descriptors,
)
from .metrics import (
    cross_boundary_intrusion,
    evaluate_cil_sequence,
    holm_adjust,
    log_sigma_error,
    paired_contrast,
    per_dim_wasserstein1,
)

__version__ = "1.0.0"
