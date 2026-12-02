"""NAVL-AW-JEPA encoders, Laplace-Lift MoE predictor, full model, baselines, and transcoder."""

from fin_jepa.models.baselines import (
    TRANSFORMER_PRESETS,
    CalibratedSSVIBaseline,
    HARRVLinearSurfaceBaseline,
    LightGBMTabularBaseline,
    PCASurfaceVARBaseline,
    StickyStrikePersistenceBaseline,
    SupervisedSameBackboneBaseline,
    SupervisedTransformerBaseline,
    TransformerBaselineConfig,
    UnconstrainedMLPJEPA,
    UnconstrainedMLPSurfaceHead,
    compute_causal_har_features,
)
from fin_jepa.models.encoders import (
    MicrostructureSSMEncoder,
    SurfaceWNOEncoder,
    WaveletScatteringLogSig,
)
from fin_jepa.models.navl_aw_jepa import MODEL_PRESETS, NAVLAWJEPA, ModelConfig, count_parameters
from fin_jepa.models.predictor import LaplaceLiftMoEPredictor
from fin_jepa.models.transcoder import JumpReLUTemporalTranscoder

__all__ = [
    "MODEL_PRESETS",
    "TRANSFORMER_PRESETS",
    "CalibratedSSVIBaseline",
    "HARRVLinearSurfaceBaseline",
    "JumpReLUTemporalTranscoder",
    "LaplaceLiftMoEPredictor",
    "LightGBMTabularBaseline",
    "MicrostructureSSMEncoder",
    "ModelConfig",
    "NAVLAWJEPA",
    "PCASurfaceVARBaseline",
    "StickyStrikePersistenceBaseline",
    "SupervisedSameBackboneBaseline",
    "SupervisedTransformerBaseline",
    "SurfaceWNOEncoder",
    "TransformerBaselineConfig",
    "UnconstrainedMLPJEPA",
    "UnconstrainedMLPSurfaceHead",
    "WaveletScatteringLogSig",
    "compute_causal_har_features",
    "count_parameters",
]
