"""Adaptive Cylinder-Gated Thompson Sampling (ACTS) and spectral variance budgeting."""

from .acts import ACTSConfig, ACTSController, CantorBanditEnv, run_bandit_trajectory

__all__ = ["ACTSConfig", "ACTSController", "CantorBanditEnv", "run_bandit_trajectory"]
