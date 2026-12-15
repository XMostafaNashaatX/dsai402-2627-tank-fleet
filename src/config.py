"""Central configuration: Egyptian lubricants & industrial greases blending-plant-to-distributor
network, shifted stress regimes, seed partitions, and PPO hyper-parameters.

Operational setting:
  An Egyptian blending & packaging facility blends imported US base oils and additives into finished
  lubricants and greases (PCMO passenger car motor oils, HDDO heavy-duty diesel oils, industrial /
  equipment oils, and food-grade / industrial greases) and dispatches outbound bulk/palletized loads
  to 3 regional distributor depots using 2 dedicated distribution trucks over a 30-day horizon.

Units: volumes in kL (metric-ton equivalent finished lubricant stock), distances in km, time in
operational days. All numerical constants are strictly invariant for checkpoint compatibility.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"

# --------------------------------------------------------------------------------------
# Discrete truck load fractions (bulk compartments / palletized load tiers)
# --------------------------------------------------------------------------------------
FRACS = [0.25, 0.50, 0.75, 1.00]

# Regional distributor hub labels (index-aligned with NOMINAL_CFG arrays)
DISTRIBUTOR_LABELS = [
    "Distributor 1 (PCMO/Automotive Hub - 40 km)",
    "Distributor 2 (Heavy-Duty/Fleet Hub - 90 km)",
    "Distributor 3 (Industrial & Grease Hub - 150 km)",
]
DISTRIBUTOR_SHORT = ["Dist 1 (PCMO)", "Dist 2 (HDDO)", "Dist 3 (Ind/Grease)"]

# --------------------------------------------------------------------------------------
# Nominal operating configuration (N = 3 regional distributor depots, T = 2 outbound trucks, H = 30d)
# --------------------------------------------------------------------------------------
NOMINAL_CFG = {
    "horizon": 30,
    "capacity": [120.0, 90.0, 70.0],      # kL distributor warehouse receiving / storage cap
    "mean_demand": [15.0, 11.0, 8.0],     # kL/day baseline dealer off-take (PCMO, HDDO, Ind/Grease)
    "distance": [40.0, 90.0, 150.0],      # km one-way Egyptian blending plant -> regional distributor
    "payload": [80.0, 50.0],              # kL outbound truck capacity (bulk/palletized heavy & medium)
    "speed": 120.0,                       # km/day effective freight corridor speed (clear roads)
    "cong_mult": (1.0, 1.8),              # freight corridor transit multiplier (clear, congested)
    "p_to_cong": 0.20,                    # P(clear -> congested freight corridor)
    "p_to_free": 0.35,                    # P(congested -> clear freight corridor)
    "cost_per_km": 0.004,                 # freight operating cost units per km travelled
    "fixed_trip_cost": 0.3,               # fixed dispatch / loading-dock cost units per round trip
    "init_fill": (0.40, 0.90),            # initial distributor warehouse stock fraction ~ U(lo, hi)
}


def make_cfg(**overrides) -> dict:
    """Return a deep copy of the nominal configuration with overrides applied."""
    cfg = copy.deepcopy(NOMINAL_CFG)
    cfg.update(copy.deepcopy(overrides))
    return cfg


# --------------------------------------------------------------------------------------
# Zero-shot stress-test regimes (no retraining / no recalibration)
# --------------------------------------------------------------------------------------
SCENARIOS = {
    "Nominal": make_cfg(),
    "Demand +20%": make_cfg(mean_demand=[d * 1.2 for d in NOMINAL_CFG["mean_demand"]]),
    "Heavy congestion": make_cfg(p_to_cong=0.50, p_to_free=0.15),
    "Demand +20% & congestion": make_cfg(
        mean_demand=[d * 1.2 for d in NOMINAL_CFG["mean_demand"]], p_to_cong=0.50, p_to_free=0.15
    ),
    "New layout": make_cfg(
        capacity=[100.0, 110.0, 60.0], mean_demand=[14.0, 10.0, 7.0], distance=[70.0, 50.0, 130.0]
    ),
}

SCENARIO_DESCRIPTIONS = {
    "Nominal": "Baseline Egyptian blending-plant-to-distributor lubricant demand & corridor flow",
    "Demand +20%": "Peak seasonal / commercial-fleet lubricant & grease demand surge (+20%)",
    "Heavy congestion": "Persistent highway freight bottleneck (p_to_cong=0.50, p_to_free=0.15)",
    "Demand +20% & congestion": "Compounded peak lubricant demand surge + freight corridor bottleneck",
    "New layout": "Restructured regional distributor network (new warehouse caps & distances)",
}

# --------------------------------------------------------------------------------------
# Seed governance (three disjoint partitions -> zero leakage)
# --------------------------------------------------------------------------------------
SEEDS = [0, 1, 2]                                  # PPO training runs
TUNE_SEEDS = list(range(20_000, 20_050))           # calibration / checkpoint selection (50)
TEST_SEEDS = list(range(10_000, 10_100))           # held-out test (100)
ROBUST_SEEDS = TEST_SEEDS[:50]                     # stress-test subset (50)
DEMO_SEED = 424242                                 # 30-day dispatch-sheet audit episode
RANDOM_POLICY_SEED = 7                             # RNG of the random dispatch policy

assert not set(SEEDS) & set(TUNE_SEEDS)
assert not set(TUNE_SEEDS) & set(TEST_SEEDS)
assert not set(SEEDS) & set(TEST_SEEDS)

# Reorder-point stock-cover thresholds searched on TUNE_SEEDS
THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
DEFAULT_THR = 0.50

# --------------------------------------------------------------------------------------
# PPO hyper-parameters
# --------------------------------------------------------------------------------------
TOTAL_TIMESTEPS = 150_000
N_ENVS = 8
PPO_KWARGS = {
    "learning_rate": 3e-4,
    "n_steps": 256,          # per env -> 2048 samples / update
    "batch_size": 256,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "policy_kwargs": {"net_arch": {"pi": [128, 128], "vf": [128, 128]}},
}
VECNORM_KWARGS = {"norm_obs": False, "norm_reward": True, "gamma": 0.99}

# Artifact naming (preserved for pre-trained checkpoint compatibility)
MODEL_MASKED = "ppo_masked_seed{seed}.zip"
MODEL_UNMASKED = "ppo_unmasked_seed{seed}.zip"
VECNORM_MASKED = "vecnorm_masked_seed{seed}.pkl"
VECNORM_UNMASKED = "vecnorm_unmasked_seed{seed}.pkl"
CALIBRATION_FILE = "calibration.json"


def set_global_determinism(seed: int = 0) -> None:
    """Fix python / numpy / torch RNGs and force single-threaded deterministic CPU kernels."""
    import random

    import numpy as np
    import torch

    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
