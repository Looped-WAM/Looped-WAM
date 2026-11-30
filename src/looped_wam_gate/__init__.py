"""Oracle-guided Double-Head Adaptive Loop Gate for RoboTwin LoopWAM 5+5x4+5."""

from .gate import DoubleHeadLoopGate, gate_parameter_count
from .oracle import (
    oracle_costs,
    oracle_depth,
    exit_labels,
    decision_weights,
    weighted_bce_loss,
    per_sample_action_loss,
    beta_from_improvements,
)

__all__ = [
    "DoubleHeadLoopGate",
    "gate_parameter_count",
    "oracle_costs",
    "oracle_depth",
    "exit_labels",
    "decision_weights",
    "weighted_bce_loss",
    "per_sample_action_loss",
    "beta_from_improvements",
]
