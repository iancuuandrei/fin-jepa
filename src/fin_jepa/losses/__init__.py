"""JEPA anti-collapse geometry and filtration-stable transition losses."""

from fin_jepa.losses.adapted_sinkhorn import (
    LatentAdaptedWassersteinLoss,
    adapted_sinkhorn_tree_distance,
    sinkhorn_divergence,
)
from fin_jepa.losses.ou_likelihood import (
    CoupledOUMixtureLoss,
    closed_form_gaussian_aw2_sq,
    coupled_ou_conditional_cov,
    exact_stress_exceedance_prob,
)
from fin_jepa.losses.polar_reg import PolarRegLoss, RDMRegLoss, SIGRegLoss

__all__ = [
    "CoupledOUMixtureLoss",
    "LatentAdaptedWassersteinLoss",
    "PolarRegLoss",
    "RDMRegLoss",
    "SIGRegLoss",
    "adapted_sinkhorn_tree_distance",
    "closed_form_gaussian_aw2_sq",
    "coupled_ou_conditional_cov",
    "exact_stress_exceedance_prob",
    "sinkhorn_divergence",
]
