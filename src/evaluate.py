"""Deterministic evaluation, threshold calibration, checkpoint selection, CPU inference profiling,
30-day blending-plant outbound dispatch sheet generation, and worst-case failure auditing."""
from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DISTRIBUTOR_LABELS, DISTRIBUTOR_SHORT
from .env import TankFleetEnv
from .policies import PPOPolicy, ReorderPointPolicy

# (pretty label, kpi key)
KPI_COLUMNS = [
    ("Total reward", "reward"),
    ("Order fulfilment %", "fulfilment_pct"),
    ("Stockout rate % (depot-days)", "stockout_rate_pct"),
    ("Stockout events / episode", "stockout_events"),
    ("Rejected-load incidents / episode", "overflow_incidents"),
    ("Rejected load volume / episode (kL)", "overflow_volume"),
    ("Outbound freight cost / episode", "transport_cost"),
    ("Late replenishments / episode", "late_deliveries"),
    ("Trips / episode", "trips"),
]


def _dist_short(i: int, n: int) -> str:
    return DISTRIBUTOR_SHORT[i] if n == len(DISTRIBUTOR_SHORT) else f"Dist {i + 1}"


def _dist_label(i: int, n: int) -> str:
    return DISTRIBUTOR_LABELS[i] if n == len(DISTRIBUTOR_LABELS) else f"Distributor {i + 1}"


# ======================================================================================
# Core rollout
# ======================================================================================
def run_episode(env: TankFleetEnv, policy, seed: int, record: bool = False):
    """Roll out one full 30-day episode. Returns (kpis, trace)."""
    obs, info = env.reset(seed=int(seed))
    policy.reset(seed)
    u = env.unwrapped
    trace = []
    per_depot_so = np.zeros(u.N, dtype=np.int64)
    start_level = info["start_level"].copy()
    done = False
    while not done:
        busy_start = u.busy.copy()
        inbound_start = u.inbound.copy()
        ema_start = u.ema.copy()
        action = policy.act(obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        per_depot_so += info["stocked_out"].astype(np.int64)
        if record:
            trace.append({"action": np.asarray(action).copy(), "reward": reward,
                          "busy_start": busy_start, "inbound_start": inbound_start,
                          "ema_start": ema_start, **info})
        done = terminated or truncated
    kpis = info["kpis"]
    kpis["seed"] = int(seed)
    kpis["opening_fill_pct"] = float(100.0 * start_level.sum() / u.capacity.sum())
    for i in range(u.N):
        kpis[f"stockout_days_dist{i + 1}"] = int(per_depot_so[i])
    return kpis, trace


def evaluate(policy, cfg: dict, seeds, mask_overflow: bool = True) -> pd.DataFrame:
    """Evaluate a dispatch policy on a list of seeds; one row of KPIs per episode."""
    env = TankFleetEnv(cfg, mask_overflow=mask_overflow)
    rows = [run_episode(env, policy, s)[0] for s in seeds]
    df = pd.DataFrame(rows)
    df.insert(0, "policy", policy.name)
    return df


def summarize(df: pd.DataFrame, name: str | None = None) -> dict:
    """Aggregate per-episode KPIs into one benchmark row."""
    row = {"Policy": name or df["policy"].iloc[0], "Episodes": len(df)}
    row["Total reward"] = df["reward"].mean()
    row["Reward std"] = df["reward"].std(ddof=1)
    for label, key in KPI_COLUMNS[1:]:
        row[label] = df[key].mean()
    return row


# ======================================================================================
# Calibration & checkpoint selection (TUNE_SEEDS only)
# ======================================================================================
def calibrate_threshold(cfg: dict, seeds, thresholds, mask_overflow: bool = True):
    rows = []
    for thr in thresholds:
        df = evaluate(ReorderPointPolicy(thr), cfg, seeds, mask_overflow)
        rows.append({"thr": thr, "mean_reward": df["reward"].mean(),
                     "std_reward": df["reward"].std(ddof=1),
                     "fulfilment_pct": df["fulfilment_pct"].mean(),
                     "stockout_events": df["stockout_events"].mean()})
    table = pd.DataFrame(rows)
    best_thr = float(table.loc[table["mean_reward"].idxmax(), "thr"])
    return best_thr, table


def select_checkpoint(model_paths: dict, cfg: dict, seeds, mask_overflow: bool = True):
    """model_paths: {train_seed: path}. Returns (best_seed, table) by mean reward on `seeds`."""
    rows = []
    for s, p in model_paths.items():
        df = evaluate(PPOPolicy(p, name=f"PPO seed {s}"), cfg, seeds, mask_overflow)
        rows.append({"train_seed": s, "mean_reward": df["reward"].mean(),
                     "std_reward": df["reward"].std(ddof=1),
                     "fulfilment_pct": df["fulfilment_pct"].mean()})
    table = pd.DataFrame(rows)
    best = int(table.loc[table["mean_reward"].idxmax(), "train_seed"])
    return best, table


# ======================================================================================
# Outbound fleet capacity analysis (analytical operating limit)
# ======================================================================================
def fleet_capacity_requirement(cfg: dict) -> dict:
    """Truck-days/day needed to move mean dealer off-take with full average-size loads.

    For each corridor traffic state the round-trip time of regional distributor i is
    2*ceil(d_i*mult/speed); required truck-days per day is sum_i mean_demand_i * RT_i / mean(payload).
    Dividing by outbound fleet size T gives required utilisation; > 100 % means the 2-truck fleet
    cannot physically keep up on average (structural saturation; no dispatch algorithm can fix it).
    """
    env = TankFleetEnv(cfg)
    d, pay = env.mean_demand, env.payload.mean()
    out = {}
    req = []
    for state, mult in zip(("clear", "congested"), env.cong_mult):
        rt = np.array([2 * env._one_way_days(i, mult) for i in range(env.N)])
        r = float((d * rt).sum() / pay)
        req.append(r)
        out[f"rt_days_{state}"] = rt.tolist()
        out[f"util_req_{state}_pct"] = 100.0 * r / env.T
    pi_c = cfg["p_to_cong"] / (cfg["p_to_cong"] + cfg["p_to_free"])
    out["stationary_congestion_pct"] = 100.0 * pi_c
    out["util_req_expected_pct"] = 100.0 * ((1 - pi_c) * req[0] + pi_c * req[1]) / env.T
    out["daily_mean_demand_kL"] = float(d.sum())
    return out


# ======================================================================================
# Worst-case failure audit
# ======================================================================================
def _diagnose(row: dict, cfg: dict, cap_req: dict) -> str:
    H, T = cfg["horizon"], len(cfg["payload"])
    N = len(cfg["capacity"])
    notes = []
    if row["ppo_stockout_depot_days"] == 0 and row["ppo_rejected_incidents"] == 0:
        notes.append("no stockouts/rejected loads; low score from outbound freight cost & demand mix")
    if row["ppo_stockout_days_no_idle_truck"] > 0:
        notes.append(f"fleet saturation: on {row['ppo_stockout_days_no_idle_truck']} stockout day(s) both outbound trucks "
                     f"were already committed (fleet on the road {row['ppo_both_busy_days']}/{H} days)")
    if row["congested_days"] >= 0.4 * H:
        notes.append(f"highway freight bottleneck on {row['congested_days']}/{H} days locked "
                     f"{row['ppo_congested_trip_truck_days']} truck-days in stretched round trips")
    if row["demand_vs_plan_pct"] >= 5.0:
        notes.append(f"realised dealer off-take {row['demand_vs_plan_pct']:+.1f}% vs plan")
    if row["opening_fill_pct"] < 55.0:
        notes.append(f"low opening distributor stock ({row['opening_fill_pct']:.0f}% of network receiving cap)")
    if row["ppo_stockout_depot_days"] > 0:
        far = int(np.argmax(cfg["distance"])) + 1
        wi = row["worst_distributor"]
        notes.append(f"worst hub: {_dist_short(wi - 1, N)} ({cfg['distance'][wi - 1]:.0f} km"
                     + (", most remote hub" if wi == far else "") + ")")
    if cap_req["util_req_expected_pct"] > 100.0:
        notes.append(f"structural limit: expected required fleet utilisation "
                     f"{cap_req['util_req_expected_pct']:.0f}% > 100% ({T} trucks)")
    return "; ".join(notes) if notes else "mixed minor losses"


def failure_audit(ppo, baseline, cfg: dict, seeds, regime: str, k: int = 5,
                  mask_overflow: bool = True) -> pd.DataFrame:
    """Identify the k lowest-reward PPO episodes and contrast them with the tuned baseline."""
    env = TankFleetEnv(cfg, mask_overflow=mask_overflow)
    plan = float(np.sum(cfg["mean_demand"])) * cfg["horizon"]
    cap_req = fleet_capacity_requirement(cfg)
    rows = []
    for s in seeds:
        kp, _ = run_episode(env, ppo, s)
        kb, _ = run_episode(env, baseline, s)
        so = [kp[f"stockout_days_dist{i + 1}"] for i in range(env.N)]
        rows.append({
            "regime": regime, "seed": s,
            "ppo_reward": kp["reward"], "baseline_reward": kb["reward"],
            "ppo_minus_baseline": kp["reward"] - kb["reward"],
            "ppo_fulfilment_pct": kp["fulfilment_pct"], "baseline_fulfilment_pct": kb["fulfilment_pct"],
            "ppo_stockout_depot_days": kp["stockout_tank_days"],
            "baseline_stockout_depot_days": kb["stockout_tank_days"],
            "ppo_rejected_incidents": kp["overflow_incidents"],
            "ppo_trips": kp["trips"], "ppo_fleet_util_pct": kp["fleet_utilisation_pct"],
            "ppo_both_busy_days": kp["both_trucks_busy_days"],
            "ppo_stockout_days_no_idle_truck": kp["dryout_days_no_idle_truck"],
            "ppo_congested_trip_truck_days": kp["congested_trip_truck_days"],
            "congested_days": kp["congested_days"],
            "demand_vs_plan_pct": 100.0 * (kp["demand"] / plan - 1.0),
            "opening_fill_pct": kp["opening_fill_pct"],
            "worst_distributor": int(np.argmax(so)) + 1,
        })
    df = pd.DataFrame(rows).sort_values("ppo_reward").head(k).reset_index(drop=True)
    df["diagnosis"] = [_diagnose(r, cfg, cap_req) for r in df.to_dict("records")]
    return df


# ======================================================================================
# 30-day blending-plant outbound dispatch & distributor inventory sheet
# ======================================================================================
def dispatch_sheet(policy, cfg: dict, seed: int, mask_overflow: bool = True):
    env = TankFleetEnv(cfg, mask_overflow=mask_overflow)
    kpis, trace = run_episode(env, policy, seed, record=True)
    N, T = env.N, env.T
    rows = []
    for rec in trace:
        cong_flag = int(rec["congested"])
        row = {
            "Day": rec["day"],
            "Corridor Traffic": "CONGESTED" if cong_flag else "clear",
            "Cong mult": round(float(env.cong_mult[cong_flag]), 1),
        }
        for i in range(N):
            dname = _dist_short(i, N)
            lvl_i = float(rec["start_level"][i])
            inb_i = float(rec["inbound_start"][i])
            ema_i = max(float(rec["ema_start"][i]), 1e-6)
            row[f"{dname} stock kL"] = round(lvl_i, 1)
            row[f"{dname} fill %"] = round(100.0 * lvl_i / env.capacity[i], 1)
            row[f"{dname} cover (d)"] = round((lvl_i + inb_i) / ema_i, 2)
        for k in range(T):
            d = [x for x in rec["dispatches"] if x["truck"] == k]
            if rec["busy_start"][k] > 0:
                txt = f"en route ({int(rec['busy_start'][k])}d to return)"
            elif d and d[0]["status"] == "cancelled":
                txt = (f"HOLD (cap interlock cancelled {d[0]['requested']:.1f} kL "
                       f"-> Dist {d[0]['tank'] + 1})")
            elif d:
                x = d[0]
                txt = f"Truck {k} -> Dist {x['tank'] + 1}, {x['qty']:.1f} kL, ETA {x['eta']}d"
                if x["status"] == "downsized":
                    txt += f" (capped from {x['requested']:.1f})"
            else:
                txt = "hold at blending plant"
            row[f"Truck {k} ({env.payload[k]:.0f} kL bulk/pallet)"] = txt
        row["Replenishments"] = "; ".join(
            f"T{a['truck']}->Dist{a['tank'] + 1} {a['accepted']:.1f} kL" + (" LATE" if a["late"] else "")
            for a in rec["arrivals"]) or "-"
        row["Dealer Demand kL"] = round(float(rec["demand"].sum()), 2)
        row["Orders Served kL"] = round(float(rec["served"].sum()), 2)
        so_list = [f"Dist {i + 1}" for i in range(N) if rec["stocked_out"][i]]
        row["Stockouts"] = ", ".join(so_list) if so_list else "-"
        row["Rejected kL"] = round(float(rec["ov_units"]), 2)
        row["Freight cost"] = round(float(rec["trip_cost"]), 3)
        row["Daily score"] = round(float(rec["reward"]), 3)
        rows.append(row)
    return pd.DataFrame(rows), trace, kpis, env


# ======================================================================================
# CPU inference cost profiler (Engineer-track requirement)
# ======================================================================================
def profile_inference(model_path: str | Path, cfg: dict, seeds, n_calls: int = 2000,
                      n_episodes: int = 20) -> dict:
    import torch

    model_path = Path(model_path)
    t0 = time.perf_counter()
    ppo = PPOPolicy(model_path)
    load_ms = 1000.0 * (time.perf_counter() - t0)
    params = list(ppo.model.policy.parameters())
    n_params = int(sum(p.numel() for p in params))
    param_kb = sum(p.numel() * p.element_size() for p in params) / 1024.0

    env = TankFleetEnv(cfg)
    obs, _ = env.reset(seed=int(seeds[0]))
    for _ in range(50):  # warm-up
        ppo.act(obs, env)
    lat = np.empty(n_calls)
    for j in range(n_calls):
        t = time.perf_counter()
        ppo.act(obs, env)
        lat[j] = time.perf_counter() - t
    lat_ms = 1000.0 * lat

    ep_ms = []
    for s in list(seeds)[:n_episodes]:
        t = time.perf_counter()
        run_episode(env, ppo, s)
        ep_ms.append(1000.0 * (time.perf_counter() - t))

    tracemalloc.start()
    run_episode(env, ppo, int(seeds[0]))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "model_file": model_path.name,
        "model_size_kb": model_path.stat().st_size / 1024.0,
        "parameters": n_params,
        "param_memory_kb": param_kb,
        "load_time_ms": load_ms,
        "latency_ms_mean": float(lat_ms.mean()),
        "latency_ms_p50": float(np.percentile(lat_ms, 50)),
        "latency_ms_p95": float(np.percentile(lat_ms, 95)),
        "latency_ms_p99": float(np.percentile(lat_ms, 99)),
        "decisions_per_sec": float(1000.0 / lat_ms.mean()),
        "episode_ms_mean": float(np.mean(ep_ms)),
        "episode_ms_max": float(np.max(ep_ms)),
        "episode_peak_alloc_kb": peak / 1024.0,
        "torch_threads": torch.get_num_threads(),
        "device": "cpu",
    }
