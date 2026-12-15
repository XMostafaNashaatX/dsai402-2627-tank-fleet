"""Offline multi-seed PPO training for Egyptian lubricants & industrial greases outbound dispatch
(warehouse receiving-cap interlock ON & OFF) + calibration -> artifacts/.

Usage:
    python train.py                         # full run: 3 seeds x {masked, unmasked} x 150k steps
    python train.py --timesteps 20000       # quick smoke run

This is the ONLY script that calls ``model.learn()``. ``demo.py`` only loads the saved weights.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import pandas as pd

from src.config import (ARTIFACTS, CALIBRATION_FILE, DEFAULT_THR, MODEL_MASKED, MODEL_UNMASKED,
                        N_ENVS, NOMINAL_CFG, PPO_KWARGS, SEEDS, THRESHOLDS, TOTAL_TIMESTEPS,
                        TUNE_SEEDS, VECNORM_KWARGS, VECNORM_MASKED, VECNORM_UNMASKED,
                        set_global_determinism)
from src.env import TankFleetEnv
from src.evaluate import calibrate_threshold, select_checkpoint
from src.visualize import plot_calibration, plot_training_curves


def make_env_fn(cfg: dict, mask: bool, log_dir: Path, rank: int):
    from stable_baselines3.common.monitor import Monitor

    def _init():
        env = TankFleetEnv(cfg, mask_overflow=mask)
        return Monitor(env, filename=str(log_dir / f"monitor_{rank}"))

    return _init


def train_one(seed: int, mask: bool, timesteps: int) -> dict:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    tag = "masked" if mask else "unmasked"
    log_dir = ARTIFACTS / "logs" / f"{tag}_seed{seed}"
    log_dir.mkdir(parents=True, exist_ok=True)
    set_global_determinism(seed)
    venv = DummyVecEnv([make_env_fn(NOMINAL_CFG, mask, log_dir, r) for r in range(N_ENVS)])
    venv = VecNormalize(venv, **VECNORM_KWARGS)
    model = PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=0, **PPO_KWARGS)
    t0 = time.perf_counter()
    model.learn(total_timesteps=timesteps, progress_bar=False)
    wall = time.perf_counter() - t0
    model_name = (MODEL_MASKED if mask else MODEL_UNMASKED).format(seed=seed)
    vn_name = (VECNORM_MASKED if mask else VECNORM_UNMASKED).format(seed=seed)
    model.save(str(ARTIFACTS / model_name))
    venv.save(str(ARTIFACTS / vn_name))
    venv.close()
    print(f"  [{tag:8s}] seed {seed}: {timesteps:,} steps in {wall:6.1f}s "
          f"({timesteps / wall:,.0f} steps/s) -> artifacts/{model_name}")
    return {"seed": seed, "variant": tag, "timesteps": timesteps, "wall_s": round(wall, 2),
            "model": model_name, "vecnormalize": vn_name}


def load_curve(log_dir: Path) -> pd.DataFrame:
    frames = [pd.read_csv(f, skiprows=1) for f in sorted(log_dir.glob("monitor_*.monitor.csv"))]
    return pd.concat(frames).sort_values("t").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--skip-unmasked", action="store_true")
    args = ap.parse_args()

    import gymnasium
    import numpy
    import stable_baselines3
    import torch

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    runs = []
    variants = [True] if args.skip_unmasked else [True, False]
    print(f"Training PPO (Lubricants & Greases Outbound Dispatch): seeds={args.seeds}, "
          f"variants={['masked', 'unmasked'][:len(variants)]}, {args.timesteps:,} steps each, "
          f"{N_ENVS} DummyVecEnv workers")
    for mask in variants:
        for s in args.seeds:
            runs.append(train_one(s, mask, args.timesteps))

    # ---------------- training curves ----------------
    curves = {}
    for r in runs:
        curves[f"{r['variant']} seed {r['seed']}"] = load_curve(ARTIFACTS / "logs" / f"{r['variant']}_seed{r['seed']}")
    plot_training_curves(curves, ARTIFACTS / "training_curves.png")

    # ---------------- calibration on TUNE_SEEDS only ----------------
    print("Calibrating distributor reorder-point threshold on TUNE_SEEDS (50 validation episodes)...")
    best_thr, thr_table = calibrate_threshold(NOMINAL_CFG, TUNE_SEEDS, THRESHOLDS, mask_overflow=True)
    print(thr_table.to_string(index=False, float_format=lambda x: f"{x:8.3f}"))
    print(f"  best_thr = {best_thr:.2f}")
    plot_calibration(thr_table, best_thr, ARTIFACTS / "calibration_threshold.png")

    print("Selecting production checkpoint on TUNE_SEEDS...")
    masked_paths = {s: ARTIFACTS / MODEL_MASKED.format(seed=s) for s in args.seeds}
    demo_seed, ck_table = select_checkpoint(masked_paths, NOMINAL_CFG, TUNE_SEEDS, mask_overflow=True)
    print(ck_table.to_string(index=False, float_format=lambda x: f"{x:8.3f}"))
    calib = {
        "best_thr": best_thr,
        "default_thr": DEFAULT_THR,
        "threshold_table": thr_table.to_dict("records"),
        "demo_model_seed": demo_seed,
        "checkpoint_table_masked": ck_table.to_dict("records"),
        "train_seeds": list(args.seeds),
        "tune_seeds": [TUNE_SEEDS[0], TUNE_SEEDS[-1]],
        "timesteps_per_seed": args.timesteps,
        "runs": runs,
    }
    if not args.skip_unmasked:
        unmasked_paths = {s: ARTIFACTS / MODEL_UNMASKED.format(seed=s) for s in args.seeds}
        um_seed, um_table = select_checkpoint(unmasked_paths, NOMINAL_CFG, TUNE_SEEDS, mask_overflow=False)
        print(um_table.to_string(index=False, float_format=lambda x: f"{x:8.3f}"))
        calib["unmasked_model_seed"] = um_seed
        calib["checkpoint_table_unmasked"] = um_table.to_dict("records")
    calib["environment"] = {
        "python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__,
        "gymnasium": gymnasium.__version__, "stable_baselines3": stable_baselines3.__version__,
    }
    calib["total_training_wall_s"] = round(time.perf_counter() - t_start, 1)
    with open(ARTIFACTS / CALIBRATION_FILE, "w") as f:
        json.dump(calib, f, indent=2)
    print(f"Production checkpoint: masked seed {demo_seed}; artifacts written to {ARTIFACTS}")
    print(f"Total training + calibration time: {calib['total_training_wall_s']:.1f}s")


if __name__ == "__main__":
    main()
