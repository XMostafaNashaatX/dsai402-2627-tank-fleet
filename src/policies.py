"""Outbound dispatch policies for lubricants & industrial greases distribution:
random, calibrated reorder-point (industry replenishment rule), and PPO inference loader.

All policies expose the same interface::

    policy.reset(episode_seed)          # called once per episode
    action = policy.act(obs, env)       # env is the (unwrapped) TankFleetEnv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import FRACS


class RandomPolicy:
    """Uniformly random truck/distributor/load-tier orders (lower bound). Seeded per episode."""

    name = "Random"

    def __init__(self, base_seed: int = 7):
        self.base_seed = int(base_seed)
        self.rng = np.random.default_rng(self.base_seed)

    def reset(self, episode_seed: int | None = None) -> None:
        self.rng = np.random.default_rng([self.base_seed, int(episode_seed or 0)])

    def act(self, obs, env) -> np.ndarray:
        nvec = env.unwrapped.action_space.nvec
        return np.array([self.rng.integers(0, n) for n in nvec], dtype=np.int64)


class ReorderPointPolicy:
    """Classic (s, S) distributor stock-cover replenishment rule used by blending-plant dispatchers.

    For every regional distributor whose inventory position ``(level + inbound) / capacity`` falls
    below ``thr`` (lowest stock cover first), assign the idle outbound truck delivering the largest
    feasible bulk/palletized load tier within the distributor's available warehouse receiving cap
    ``capacity - level - inbound``. Ties break in favour of the smaller truck (50 kL) so the heavy
    80 kL truck stays available at the blending plant. Distributors with no feasible load are skipped.
    """

    def __init__(self, thr: float = 0.5, name: str | None = None):
        self.thr = float(thr)
        self.name = name or f"Baseline ({int(round(self.thr * 100))}%)"

    def reset(self, episode_seed: int | None = None) -> None:
        return None

    def act(self, obs, env) -> np.ndarray:
        u = env.unwrapped
        cap, lvl, inb, pay = u.capacity, u.level, u.inbound, u.payload
        action = np.zeros(2 * u.T, dtype=np.int64)
        idle = [k for k in range(u.T) if u.busy[k] == 0]
        pos = (lvl + inb) / cap
        for i in sorted(np.flatnonzero(pos < self.thr), key=lambda j: pos[j]):
            if not idle:
                break
            room = cap[i] - lvl[i] - inb[i]
            best = None
            for k in idle:
                fits = [f for f in range(len(FRACS)) if FRACS[f] * pay[k] <= room + 1e-9]
                if not fits:
                    continue
                q = FRACS[fits[-1]] * pay[k]
                key = (q, -pay[k])
                if best is None or key > best[0]:
                    best = (key, k, fits[-1])
            if best is None:
                continue
            _, k, f = best
            action[2 * k] = i + 1
            action[2 * k + 1] = f
            idle.remove(k)
        return action


class PPOPolicy:
    """Deterministic (greedy) CPU inference wrapper around a saved Stable-Baselines3 PPO model."""

    def __init__(self, model_path: str | Path, name: str = "PPO"):
        from stable_baselines3 import PPO

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Missing trained weights: {self.model_path}. Run `python train.py` first."
            )
        self.model = PPO.load(str(self.model_path), device="cpu")
        self.name = name

    def reset(self, episode_seed: int | None = None) -> None:
        return None

    def act(self, obs, env) -> np.ndarray:
        action, _ = self.model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.int64)
