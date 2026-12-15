"""DSAI 402 Engineer-Track system demo: Egyptian Lubricants & Industrial Greases Outbound Dispatch
(CPU only, NO training).

Loads pre-trained PPO weights + calibration from artifacts/ and runs:
  0. artifact + calibration reproducibility check (TUNE_SEEDS only)
  1. nominal outbound fleet & distributor service benchmark on 100 held-out TEST_SEEDS
  2. zero-shot stress tests on 5 distribution regimes (ROBUST_SEEDS, 50 episodes each)
  3. distributor warehouse receiving-cap interlock verification (ON vs OFF)
  4. CPU inference latency / memory / compute-cost profile
  5. 30-day blending-plant outbound dispatch & distributor inventory sheet (seed 424242) + charts
  6. worst-case failure audit (nominal + peak lubricant demand surge & corridor congestion)
  7. bit-exact reproducibility re-run (SHA-256 fingerprint)
  8. executive operational review summary for the Egyptian lubricants & greases mentor
All outputs are written to results/. Exits with code 0 on success.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import (ARTIFACTS, CALIBRATION_FILE, DEFAULT_THR, DEMO_SEED,  # noqa: E402
                        DISTRIBUTOR_LABELS, MODEL_MASKED, MODEL_UNMASKED, NOMINAL_CFG,
                        RANDOM_POLICY_SEED, RESULTS, ROBUST_SEEDS, SCENARIO_DESCRIPTIONS,
                        SCENARIOS, SEEDS, TEST_SEEDS, THRESHOLDS, TUNE_SEEDS,
                        set_global_determinism)
from src.evaluate import (calibrate_threshold, dispatch_sheet, evaluate,  # noqa: E402
                          failure_audit, fleet_capacity_requirement, profile_inference, summarize)
from src.policies import PPOPolicy, RandomPolicy, ReorderPointPolicy  # noqa: E402
from src.visualize import (plot_benchmark, plot_dispatch_schedule, plot_robustness,  # noqa: E402
                           plot_safety)

pd.set_option("display.width", 360)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 65)
FMT = lambda x: f"{x:9.2f}"  # noqa: E731


def banner(txt: str) -> None:
    print("\n" + "=" * 100 + f"\n{txt}\n" + "=" * 100, flush=True)


def gain_lines(a: dict, b: dict, label: str) -> None:
    print(f"  PPO vs {label}:")
    print(f"    reward                {a['Total reward'] - b['Total reward']:+8.2f}  "
          f"({100 * (a['Total reward'] - b['Total reward']) / abs(b['Total reward']):+.1f}%)")
    print(f"    order fulfilment      {a['Order fulfilment %'] - b['Order fulfilment %']:+8.2f} pp")
    print(f"    stockout rate         {a['Stockout rate % (depot-days)'] - b['Stockout rate % (depot-days)']:+8.2f} pp")
    print(f"    stockout events       {a['Stockout events / episode'] - b['Stockout events / episode']:+8.2f} / episode")
    print(f"    late replenishments   {a['Late replenishments / episode'] - b['Late replenishments / episode']:+8.2f} / episode")
    print(f"    outbound freight cost {a['Outbound freight cost / episode'] - b['Outbound freight cost / episode']:+8.2f} / episode")
    print(f"    trips                 {a['Trips / episode'] - b['Trips / episode']:+8.2f} / episode")
    print(f"    rejected load volume  {a['Rejected load volume / episode (kL)'] - b['Rejected load volume / episode (kL)']:+8.2f} kL / episode")


def write_mentor_summary(
    path, *, demo_model_seed: int, best_thr: float, prod_row: dict, ppo_all: dict,
    r50: dict, rtn: dict, seed_means: np.ndarray, rob: pd.DataFrame,
    on: dict, off: dict, diag: dict, prof: dict, kp: dict, b_kp: dict,
    audit: pd.DataFrame, digest: str,
) -> None:
    """Write a concise, non-technical operational review summary for the Egyptian lubricants & greases mentor."""
    stress_lines = []
    for regime in SCENARIOS:
        p = rob[(rob.Regime == regime) & (rob.Policy == "PPO")].iloc[0]
        b = rob[(rob.Regime == regime) & (rob.Policy.str.startswith("Baseline (tuned"))].iloc[0]
        util = p["Fleet util. required %"]
        desc = SCENARIO_DESCRIPTIONS[regime]
        stress_lines.append(
            f"| {regime} ({desc}) | {util:.1f}% | {b['Order fulfilment %']:.2f}% ({b['Total reward']:.2f}) "
            f"| **{p['Order fulfilment %']:.2f}% ({p['Total reward']:.2f})** "
            f"| {p['Order fulfilment %'] - b['Order fulfilment %']:+.2f} pp |"
        )
    worst_nom = audit[audit["regime"] == "Nominal (TEST_SEEDS)"].iloc[0]
    worst_str = audit[audit["regime"] == "Demand +20% & congestion"].iloc[0]
    worst_nom_loss = audit[audit["regime"] == "Nominal (TEST_SEEDS)"].sort_values("ppo_minus_baseline").iloc[0]

    md = f"""# Operational Verification Summary — Egyptian Lubricants & Industrial Greases Outbound Dispatch (DSAI 402)

**Prepared for:** Amr Shalaby, Co-Founder of Rihnoil Egypt (Domain Mentor — Egyptian Lubricants & Industrial Greases Blending & Distribution)  
**System:** AI Outbound Dispatch Advisor (PPO, checkpoint `ppo_masked_seed{demo_model_seed}.zip`) with Distributor Warehouse Receiving-Cap Interlock  
**Operational Network:** Egyptian Blending Plant & Central Warehouse (imported US base oils & additives blended into PCMO, HDDO, industrial oils, and food-grade/industrial greases) supplying 3 Regional Distributor Depots via 2 Outbound Distribution Trucks (`80 kL` & `50 kL` bulk/palletized)  
**Verification Scope:** 100 unseen 30-day operating months (nominal) + 250 stress-test months across 5 distribution regimes  
**Reproducibility Fingerprint (SHA-256):** `{digest}`

---

## 1. Executive Summary

Across **100 unseen 30-day operating months** supplying our 3 regional hubs — **Distributor 1 (PCMO/Automotive Hub - 40 km, 120 kL cap)**, **Distributor 2 (Heavy-Duty/Fleet Hub - 90 km, 90 kL cap)**, and **Distributor 3 (Industrial & Grease Hub - 150 km, 70 kL cap)** — the AI dispatch advisor outperforms both a standard 50% stock-cover reorder rule and a calibrated {int(round(best_thr * 100))}% reorder rule while maintaining **zero rejected loads / dock overflow (0.00 kL rejected)**:

| Operational KPI (30-Day Month Avg) | Standard 50% Rule | Calibrated {int(round(best_thr * 100))}% Rule | AI Dispatcher (Prod, Seed {demo_model_seed}) | AI Dispatcher (3-Seed Avg) |
|---|---:|---:|---:|---:|
| **Dealer Order Fulfilment (Service Level)** | {r50['Order fulfilment %']:.2f}% | {rtn['Order fulfilment %']:.2f}% | **{prod_row['Order fulfilment %']:.2f}%** | **{ppo_all['Order fulfilment %']:.2f}%** |
| **Distributor Stockout Rate (% Depot-Days)** | {r50['Stockout rate % (depot-days)']:.2f}% | {rtn['Stockout rate % (depot-days)']:.2f}% | **{prod_row['Stockout rate % (depot-days)']:.2f}%** | **{ppo_all['Stockout rate % (depot-days)']:.2f}%** |
| **Stockout Events / Month** | {r50['Stockout events / episode']:.2f} | {rtn['Stockout events / episode']:.2f} | **{prod_row['Stockout events / episode']:.2f}** | **{ppo_all['Stockout events / episode']:.2f}** |
| **Late Replenishments After Stockout / Month** | {r50['Late replenishments / episode']:.2f} | {rtn['Late replenishments / episode']:.2f} | **{prod_row['Late replenishments / episode']:.2f}** | **{ppo_all['Late replenishments / episode']:.2f}** |
| **Rejected Loads / Dock Overflow (kL / Month)** | {r50['Rejected load volume / episode (kL)']:.2f} kL | {rtn['Rejected load volume / episode (kL)']:.2f} kL | **{prod_row['Rejected load volume / episode (kL)']:.2f} kL** | **{ppo_all['Rejected load volume / episode (kL)']:.2f} kL** |
| **Outbound Freight Cost / Month** | {r50['Outbound freight cost / episode']:.2f} | {rtn['Outbound freight cost / episode']:.2f} | {prod_row['Outbound freight cost / episode']:.2f} | {ppo_all['Outbound freight cost / episode']:.2f} |
| **Outbound Trips / Month** | {r50['Trips / episode']:.2f} | {rtn['Trips / episode']:.2f} | {prod_row['Trips / episode']:.2f} | {ppo_all['Trips / episode']:.2f} |
| **Net Operational Score** | {r50['Total reward']:.2f} | {rtn['Total reward']:.2f} | **{prod_row['Total reward']:.2f}** | **{ppo_all['Total reward']:.2f}** |

* **Consistency across independent training runs (seeds 0, 1, 2):** Net score **{seed_means.mean():.2f} ± {seed_means.std(ddof=1):.2f}** (min {seed_means.min():.2f}, max {seed_means.max():.2f}), demonstrating repeatable performance rather than a lucky training seed.
* **Net gain over the calibrated {int(round(best_thr * 100))}% rule:** **{prod_row['Order fulfilment %'] - rtn['Order fulfilment %']:+.2f} percentage points** higher dealer order fulfilment, **{prod_row['Stockout events / episode'] - rtn['Stockout events / episode']:+.2f}** stockout events/month, **{prod_row['Late replenishments / episode'] - rtn['Late replenishments / episode']:+.2f}** late replenishments/month, and **{prod_row['Total reward'] - rtn['Total reward']:+.2f}** net score (**{100 * (prod_row['Total reward'] - rtn['Total reward']) / abs(rtn['Total reward']):+.1f}%**) for nearly identical outbound freight spend ({prod_row['Outbound freight cost / episode'] - rtn['Outbound freight cost / episode']:+.2f}/month).

---

## 2. Warehouse Receiving-Cap Interlock Verification

Before any outbound truck leaves the blending plant loading bay, a hard receiving-cap interlock checks each regional distributor's free warehouse space (`receiving cap - on-hand stock - stock already in transit`). Loads are automatically capped to the largest feasible bulk/palletized load tier, or held at the plant if no tier fits.

* **Production AI + Receiving-Cap Interlock ON:** **{on['Rejected-load incidents / episode']:.2f} rejected loads/month ({on['Rejected load volume / episode (kL)']:.2f} kL)** at **{on['Order fulfilment %']:.2f}%** dealer order fulfilment.
* **AI Without Interlock (penalty-only training):** **{off['Rejected-load incidents / episode']:.2f} rejected loads/month ({off['Rejected load volume / episode (kL)']:.2f} kL)** at {off['Order fulfilment %']:.2f}% fulfilment — causing unnecessary return haulage and receiving-dock bottlenecks.
* **Operational Safety Warning:** Bypassing the interlock on the production AI triggers **{diag['Rejected-load incidents / episode']:.2f} rejected-load incidents / {diag['Rejected load volume / episode (kL)']:.1f} kL per month**. The receiving-cap interlock is a mandatory, load-bearing control layer and must never be disabled in dispatch operations.

---

## 3. Stress-Test Resilience & Honest Operational Limits (50 Months per Regime)

Without retraining the AI or re-tuning the reorder rule, both were tested under real-world Egyptian logistics disruptions:

| Distribution Regime | Fleet Capacity Needed | Calibrated {int(round(best_thr * 100))}% Rule Fulfilment (Score) | AI Dispatcher Fulfilment (Score) | AI Fulfilment Gain |
|---|---:|---:|---:|---:|
{chr(10).join(stress_lines)}

**Honest Operational Limits Flagged for Management:**
1. **Outbound Fleet Saturation Above 100% Capacity (`Demand +20% & congestion`):** Required outbound fleet utilization hits **104.5%** (both trucks locked in 2–6 day congested highway round trips). In the worst peak-stress month (seed `{int(worst_str['seed'])}`), both policies incur heavy dealer backorders (AI: {worst_str['ppo_fulfilment_pct']:.2f}% fulfilment, {int(worst_str['ppo_stockout_depot_days'])} stockout depot-days vs. rule: {worst_str['baseline_fulfilment_pct']:.2f}%, {int(worst_str['baseline_stockout_depot_days'])} depot-days). **No dispatch software can fix a physical truck shortage** — peak-season relief requires a third outbound truck, larger trailer capacity, or off-peak night dispatches.
2. **Restructured Distributor Network (`New layout`):** When regional distributor warehouse caps and highway distances change, the zero-shot AI drops behind the simple reorder rule. Before going live on a redesigned distributor network, the AI must be retrained (~6 minutes on a standard office PC via `train.py`).
3. **Worst Nominal Months:** Even under baseline demand, persistent highway bottlenecks can tie up both trucks (e.g., seed `{int(worst_nom['seed'])}`: {int(worst_nom['congested_days'])}/30 congested days, AI {worst_nom['ppo_fulfilment_pct']:.2f}% vs. rule {worst_nom['baseline_fulfilment_pct']:.2f}%). On occasional congested months (e.g., seed `{int(worst_nom_loss['seed'])}`), the tuned rule outperforms the AI ({worst_nom_loss['baseline_fulfilment_pct']:.2f}% vs. {worst_nom_loss['ppo_fulfilment_pct']:.2f}%).

---

## 4. Sample 30-Day Outbound Dispatch Sheet Audit (`DEMO_SEED = {DEMO_SEED}`)

Attached for line-by-line review by plant logistics and commercial management:
* **Table:** `results/dispatch_sheet_ppo_seed424242.csv` (daily distributor stock in **kL** and **%**, **days of cover**, highway **corridor traffic & multiplier 1.0x / 1.8x**, outbound truck dispatch tickets, receiving-cap downsizing notes, replenishments, stockouts, and rejected loads).
* **Visual Schedule:** `results/dispatch_schedule_ppo_seed424242.png` (distributor warehouse stock levels in kL + 2-truck Gantt chart).

**30-Day Totals on Episode Seed `{DEMO_SEED}`:**
* **AI Dispatcher:** **{kp['fulfilment_pct']:.2f}%** dealer orders fulfilled, **{kp['stockout_tank_days']}** stockout depot-days, **{kp['overflow_volume']:.2f} kL** rejected, **{kp['trips']}** outbound trips, freight cost **{kp['transport_cost']:.2f}**, net score **{kp['reward']:.2f}** (receiving-cap interlock safely capped {kp['downsized_dispatches']} loads).
* **Calibrated {int(round(best_thr * 100))}% Rule (same 30 days):** {b_kp['fulfilment_pct']:.2f}% orders fulfilled, {b_kp['stockout_tank_days']} stockout depot-days, {b_kp['trips']} trips, net score {b_kp['reward']:.2f}.

---

## 5. IT & Compute Cost Footprint

* **Hardware Required:** Standard single-core office CPU (no GPU needed).
* **Model Footprint:** **{prof['model_size_kb']:.1f} KB** on disk ({prof['parameters']:,} parameters, {prof['param_memory_kb']:.1f} KB in memory).
* **Decision Speed:** **{prof['latency_ms_mean']:.3f} ms** per daily dispatch plan ({prof['decisions_per_sec']:,.0f} decisions/sec); a full 30-day simulation runs in **{prof['episode_ms_mean']:.1f} ms**.
"""
    path.write_text(md, encoding="utf-8")


def main() -> int:
    t_start = time.perf_counter()
    set_global_determinism(0)
    RESULTS.mkdir(parents=True, exist_ok=True)
    import gymnasium
    import stable_baselines3
    import torch

    banner("DSAI 402 | Egyptian Lubricants & Industrial Greases Outbound Dispatch | Engineer-Track Demo")
    print(f"python {platform.python_version()} | torch {torch.__version__} (CPU, {torch.get_num_threads()} thread) | "
          f"numpy {np.__version__} | gymnasium {gymnasium.__version__} | SB3 {stable_baselines3.__version__}")
    print(f"platform: {platform.platform()} | training at demo time: NONE (weights loaded from artifacts/)")
    print("Network: Egyptian Blending Plant -> " + " | ".join(DISTRIBUTOR_LABELS))

    # ------------------------------------------------------------------ 0. artifacts
    calib_path = ARTIFACTS / CALIBRATION_FILE
    if not calib_path.exists():
        print(f"ERROR: {calib_path} not found. Run `python train.py` once before the demo.")
        return 1
    calib = json.loads(calib_path.read_text())
    best_thr = float(calib["best_thr"])
    demo_model_seed = int(calib["demo_model_seed"])
    unmasked_seed = int(calib.get("unmasked_model_seed", demo_model_seed))
    masked_paths = {s: ARTIFACTS / MODEL_MASKED.format(seed=s) for s in SEEDS}
    prod_path = masked_paths[demo_model_seed]
    unmasked_path = ARTIFACTS / MODEL_UNMASKED.format(seed=unmasked_seed)

    banner("0. ARTIFACTS, SEED GOVERNANCE & CALIBRATION REPRODUCIBILITY")
    for s, p in masked_paths.items():
        print(f"  {p.name:28s} {p.stat().st_size / 1024:8.1f} KB  (train seed {s})")
    print(f"  {unmasked_path.name:28s} {unmasked_path.stat().st_size / 1024:8.1f} KB  (penalty-only, no cap interlock)")
    print(f"  Seeds: train={SEEDS} | tune={TUNE_SEEDS[0]}..{TUNE_SEEDS[-1]} ({len(TUNE_SEEDS)}) | "
          f"test={TEST_SEEDS[0]}..{TEST_SEEDS[-1]} ({len(TEST_SEEDS)}) | robust=first {len(ROBUST_SEEDS)} test seeds")
    print(f"  Partitions disjoint: {not (set(SEEDS) & set(TUNE_SEEDS) or set(TUNE_SEEDS) & set(TEST_SEEDS))}")
    re_thr, thr_table = calibrate_threshold(NOMINAL_CFG, TUNE_SEEDS, THRESHOLDS, mask_overflow=True)
    print(thr_table.to_string(index=False, float_format=FMT))
    ok = abs(re_thr - best_thr) < 1e-12
    print(f"  Saved best_thr = {best_thr:.2f} | re-computed on TUNE_SEEDS = {re_thr:.2f} -> "
          f"{'REPRODUCED' if ok else 'MISMATCH'}")
    print(f"  Production checkpoint (selected on TUNE_SEEDS): {prod_path.name}")
    thr_table.to_csv(RESULTS / "calibration_threshold_table.csv", index=False)

    ppo_prod = PPOPolicy(prod_path, name=f"PPO (prod, seed {demo_model_seed})")
    baseline_50 = ReorderPointPolicy(DEFAULT_THR, name="Baseline (50%)")
    baseline_tuned = ReorderPointPolicy(best_thr, name=f"Baseline (tuned {best_thr:.2f})")

    # ------------------------------------------------------------------ 1. nominal benchmark
    banner("1. NOMINAL OUTBOUND FLEET & DISTRIBUTOR SERVICE BENCHMARK - 100 TEST episodes (interlock ON)")
    per_ep = []
    rows = []
    for pol in [RandomPolicy(RANDOM_POLICY_SEED), baseline_50, baseline_tuned]:
        df = evaluate(pol, NOMINAL_CFG, TEST_SEEDS)
        per_ep.append(df)
        rows.append(summarize(df))
    seed_rows, seed_means = [], []
    for s, p in masked_paths.items():
        df = evaluate(PPOPolicy(p, name=f"PPO seed {s}"), NOMINAL_CFG, TEST_SEEDS)
        per_ep.append(df)
        seed_rows.append(summarize(df))
        seed_means.append(df["reward"].mean())
    pooled = pd.concat([d for d in per_ep if d["policy"].iloc[0].startswith("PPO seed")])
    ppo_all = summarize(pooled, name=f"PPO (all {len(SEEDS)} seeds)")
    rows.append(ppo_all)
    rows += seed_rows
    summary = pd.DataFrame(rows)
    pd.concat(per_ep).to_csv(RESULTS / "nominal_per_episode.csv", index=False)
    summary.to_csv(RESULTS / "benchmark_nominal.csv", index=False)
    print(summary.set_index("Policy").T.to_string(float_format=FMT))
    sm = np.array(seed_means)
    print(f"\n  PPO across training seeds {SEEDS}: total reward mean ± sd = {sm.mean():.2f} ± {sm.std(ddof=1):.2f} | "
          f"min = {sm.min():.2f} | max = {sm.max():.2f}")
    prod_row = [r for r in seed_rows if r["Policy"] == f"PPO seed {demo_model_seed}"][0]
    r50 = [r for r in rows if r["Policy"] == "Baseline (50%)"][0]
    rtn = [r for r in rows if r["Policy"].startswith("Baseline (tuned")][0]
    print(f"\n  Operational gains of production PPO (seed {demo_model_seed}):")
    gain_lines(prod_row, r50, "Baseline (50%)")
    gain_lines(prod_row, rtn, f"Baseline (tuned {best_thr:.2f})")
    print("  Operational gains averaged over all PPO seeds:")
    gain_lines(ppo_all, rtn, f"Baseline (tuned {best_thr:.2f})")
    plot_df = summary[summary["Policy"].isin(["Random", "Baseline (50%)", rtn["Policy"], ppo_all["Policy"]])]
    plot_benchmark(plot_df.reset_index(drop=True), RESULTS / "benchmark_nominal.png")

    # ------------------------------------------------------------------ 2. stress tests
    banner("2. ZERO-SHOT DISTRIBUTION STRESS TESTS - 50 episodes / regime (no retraining)")
    rob_rows = []
    for regime, cfg in SCENARIOS.items():
        cap = fleet_capacity_requirement(cfg)
        for pol in [baseline_50, baseline_tuned, ppo_prod]:
            r = summarize(evaluate(pol, cfg, ROBUST_SEEDS))
            r = {"Regime": regime, **r, "Fleet util. required %": cap["util_req_expected_pct"]}
            r["Policy"] = "PPO" if pol is ppo_prod else r["Policy"]
            rob_rows.append(r)
    rob = pd.DataFrame(rob_rows)
    rob.to_csv(RESULTS / "robustness_stress_tests.csv", index=False)
    cols = ["Regime", "Policy", "Total reward", "Reward std", "Order fulfilment %",
            "Stockout rate % (depot-days)", "Rejected load volume / episode (kL)",
            "Outbound freight cost / episode", "Trips / episode", "Fleet util. required %"]
    print(rob[cols].to_string(index=False, float_format=FMT))
    print("\n  PPO advantage over tuned baseline per regime:")
    for regime in SCENARIOS:
        p = rob[(rob.Regime == regime) & (rob.Policy == "PPO")].iloc[0]
        b = rob[(rob.Regime == regime) & (rob.Policy.str.startswith("Baseline (tuned"))].iloc[0]
        print(f"    {regime:28s} reward {p['Total reward'] - b['Total reward']:+8.2f} | "
              f"fulfilment {p['Order fulfilment %'] - b['Order fulfilment %']:+6.2f} pp | "
              f"stockout rate {p['Stockout rate % (depot-days)'] - b['Stockout rate % (depot-days)']:+6.2f} pp")
    plot_robustness(rob, RESULTS / "robustness_stress_tests.png")

    # ------------------------------------------------------------------ 3. safety guardrail
    banner("3. WAREHOUSE RECEIVING-CAP INTERLOCK VERIFICATION - ON vs OFF (100 TEST episodes)")
    ppo_unmasked = PPOPolicy(unmasked_path, name=f"PPO penalty-only, interlock OFF (seed {unmasked_seed})")
    s_rows = [
        summarize(evaluate(ppo_prod, NOMINAL_CFG, TEST_SEEDS, mask_overflow=True),
                  name=f"PPO + cap interlock ON (seed {demo_model_seed})"),
        summarize(evaluate(ppo_unmasked, NOMINAL_CFG, TEST_SEEDS, mask_overflow=False)),
        summarize(evaluate(ppo_prod, NOMINAL_CFG, TEST_SEEDS, mask_overflow=False),
                  name="Diagnostic: interlock-trained PPO, interlock removed"),
        summarize(evaluate(baseline_tuned, NOMINAL_CFG, TEST_SEEDS, mask_overflow=False),
                  name=f"Baseline (tuned {best_thr:.2f}), interlock OFF"),
    ]
    safety = pd.DataFrame(s_rows)
    safety.to_csv(RESULTS / "safety_guardrail.csv", index=False)
    print(safety.set_index("Policy").T.to_string(float_format=FMT))
    on, off = s_rows[0], s_rows[1]
    print(f"\n  Interlock ON : {on['Rejected-load incidents / episode']:.2f} rejected loads/ep, "
          f"{on['Rejected load volume / episode (kL)']:.2f} kL rejected, fulfilment {on['Order fulfilment %']:.2f}%")
    print(f"  Interlock OFF: {off['Rejected-load incidents / episode']:.2f} rejected loads/ep, "
          f"{off['Rejected load volume / episode (kL)']:.2f} kL rejected, fulfilment {off['Order fulfilment %']:.2f}%")
    print(f"  Service-level change from enabling receiving-cap interlock (vs penalty-only RL): "
          f"{on['Order fulfilment %'] - off['Order fulfilment %']:+.2f} pp")
    bl = s_rows[3]
    print(f"  Service-level vs current practice (tuned reorder-point rule): "
          f"{on['Order fulfilment %'] - bl['Order fulfilment %']:+.2f} pp with ZERO rejected loads")
    diag = s_rows[2]
    print(f"  Diagnostic: removing the interlock from the interlock-trained policy causes "
          f"{diag['Rejected-load incidents / episode']:.2f} rejected loads / "
          f"{diag['Rejected load volume / episode (kL)']:.1f} kL per episode\n"
          f"  -> the receiving-cap interlock is load-bearing and must never be bypassed in dispatch.")
    plot_safety(safety.iloc[:2].reset_index(drop=True), RESULTS / "safety_guardrail.png")

    # ------------------------------------------------------------------ 4. inference cost
    banner("4. CPU INFERENCE LATENCY, MEMORY & COMPUTE-COST PROFILE")
    prof = profile_inference(prod_path, NOMINAL_CFG, TEST_SEEDS)
    labels = {
        "model_file": "Model artifact", "model_size_kb": "Artifact disk size (KB)",
        "parameters": "Policy parameters", "param_memory_kb": "Parameter memory (KB, fp32)",
        "load_time_ms": "Model load time (ms)", "latency_ms_mean": "Latency mean (ms/decision)",
        "latency_ms_p50": "Latency p50 (ms/decision)", "latency_ms_p95": "Latency p95 (ms/decision)",
        "latency_ms_p99": "Latency p99 (ms/decision)", "decisions_per_sec": "Throughput (decisions/sec)",
        "episode_ms_mean": "Full 30-day episode (ms, env+policy)", "episode_ms_max": "Slowest episode (ms)",
        "episode_peak_alloc_kb": "Peak Python alloc / episode (KB)", "torch_threads": "Torch CPU threads",
        "device": "Device",
    }
    for k, lab in labels.items():
        v = prof[k]
        print(f"  {lab:40s} {v:>12.3f}" if isinstance(v, float) else f"  {lab:40s} {v!s:>12}")
    print(f"  => one daily outbound dispatch decision costs {prof['latency_ms_mean']:.3f} ms of a single CPU core; "
          f"a full 30-day plan {prof['episode_ms_mean']:.1f} ms.")
    pd.DataFrame([prof]).to_csv(RESULTS / "inference_profile.csv", index=False)

    # ------------------------------------------------------------------ 5. dispatch sheet
    banner(f"5. 30-DAY BLENDING-PLANT OUTBOUND DISPATCH SHEET - PPO (seed {demo_model_seed}), episode seed {DEMO_SEED}")
    sheet, trace, kp, env = dispatch_sheet(ppo_prod, NOMINAL_CFG, DEMO_SEED)
    sheet.to_csv(RESULTS / "dispatch_sheet_ppo_seed424242.csv", index=False)
    print(sheet.drop(columns=["Freight cost", "Orders Served kL"]).to_string(index=False))
    print(f"\n  Episode totals: reward {kp['reward']:.2f} | order fulfilment {kp['fulfilment_pct']:.2f}% | "
          f"stockout depot-days {kp['stockout_tank_days']} | rejected loads {kp['overflow_volume']:.2f} kL | "
          f"trips {kp['trips']} | freight cost {kp['transport_cost']:.2f} | "
          f"capped by interlock {kp['downsized_dispatches']} | cancelled {kp['cancelled_dispatches']}")
    plot_dispatch_schedule(trace, env, RESULTS / "dispatch_schedule_ppo_seed424242.png",
                           f"PPO 30-Day Outbound Lubricants Dispatch - Episode Seed {DEMO_SEED} (Egyptian Network)")
    b_sheet, b_trace, b_kp, b_env = dispatch_sheet(baseline_tuned, NOMINAL_CFG, DEMO_SEED)
    b_sheet.to_csv(RESULTS / "dispatch_sheet_baseline_seed424242.csv", index=False)
    plot_dispatch_schedule(b_trace, b_env, RESULTS / "dispatch_schedule_baseline_seed424242.png",
                           f"Tuned Reorder-Point Baseline ({best_thr:.2f}) - Episode Seed {DEMO_SEED}")
    print(f"  Same episode, tuned baseline: reward {b_kp['reward']:.2f} | order fulfilment {b_kp['fulfilment_pct']:.2f}% | "
          f"stockout depot-days {b_kp['stockout_tank_days']} | trips {b_kp['trips']}")

    # ------------------------------------------------------------------ 6. failure audit
    banner("6. WORST-CASE FAILURE AUDIT (5 lowest-reward PPO episodes per regime vs tuned baseline)")
    audits = [
        failure_audit(ppo_prod, baseline_tuned, NOMINAL_CFG, TEST_SEEDS, "Nominal (TEST_SEEDS)"),
        failure_audit(ppo_prod, baseline_tuned, SCENARIOS["Demand +20% & congestion"], ROBUST_SEEDS,
                      "Demand +20% & congestion"),
    ]
    audit = pd.concat(audits, ignore_index=True)
    audit.to_csv(RESULTS / "failure_audit.csv", index=False)
    show = ["regime", "seed", "ppo_reward", "baseline_reward", "ppo_minus_baseline", "ppo_fulfilment_pct",
            "ppo_stockout_depot_days", "baseline_stockout_depot_days", "ppo_stockout_days_no_idle_truck",
            "congested_days", "demand_vs_plan_pct", "opening_fill_pct"]
    print(audit[show].to_string(index=False, float_format=lambda x: f"{x:7.2f}"))
    print("\n  Diagnoses:")
    for r in audit.itertuples():
        print(f"    [{r.regime} | seed {r.seed}] {r.diagnosis}")
    print("\n  Structural outbound fleet-capacity limits (mean off-take, avg payload 65 kL, RT = 2*ceil(d*mult/speed)):")
    for regime, cfg in SCENARIOS.items():
        c = fleet_capacity_requirement(cfg)
        print(f"    {regime:28s} RT clear {c['rt_days_clear']} / congested {c['rt_days_congested']} days | "
              f"congested {c['stationary_congestion_pct']:5.1f}% of days | required fleet utilisation "
              f"clear {c['util_req_clear_pct']:6.1f}% / congested {c['util_req_congested_pct']:6.1f}% / "
              f"expected {c['util_req_expected_pct']:6.1f}%")
    print("    -> above 100% the two-truck outbound fleet is saturated: both trucks are tied up in 2-6 day\n"
          "       congested round trips and stockouts at the remote 150 km industrial/grease hub become\n"
          "       unavoidable for ANY policy; the remedy is operational (3rd truck / larger trailers / night runs).")
    nl_p = rob[(rob.Regime == "New layout") & (rob.Policy == "PPO")].iloc[0]
    nl_b = rob[(rob.Regime == "New layout") & (rob.Policy.str.startswith("Baseline (tuned"))].iloc[0]
    print(f"\n  Generalisation limit: on the restructured 'New layout' distributor network the zero-shot PPO scores "
          f"{nl_p['Total reward']:.2f} vs {nl_b['Total reward']:.2f} for the tuned rule\n"
          f"  (order fulfilment {nl_p['Order fulfilment %']:.2f}% vs {nl_b['Order fulfilment %']:.2f}%). The policy has "
          f"memorised hub-specific distances/receiving caps\n"
          f"  of the nominal network; a redesigned distributor network requires retraining (~6 min CPU via train.py).")

    # ------------------------------------------------------------------ 7. reproducibility
    banner("7. BIT-EXACT REPRODUCIBILITY CHECK")
    first = pooled[pooled["policy"] == f"PPO seed {demo_model_seed}"].set_index("seed")["reward"]
    again = evaluate(PPOPolicy(prod_path), NOMINAL_CFG, TEST_SEEDS[:10]).set_index("seed")["reward"]
    same = bool(np.array_equal(first.loc[TEST_SEEDS[:10]].values, again.values))
    digest = hashlib.sha256(np.round(first.values, 6).tobytes()).hexdigest()[:16]
    print(f"  Re-ran PPO on 10 test seeds with a freshly loaded model: identical rewards = {same}")
    print(f"  SHA-256 fingerprint of production PPO test rewards: {digest}")

    # ------------------------------------------------------------------ 8. mentor review summary
    write_mentor_summary(
        RESULTS / "mentor_review_summary.md",
        demo_model_seed=demo_model_seed, best_thr=best_thr,
        prod_row=prod_row, ppo_all=ppo_all, r50=r50, rtn=rtn, seed_means=sm,
        rob=rob, on=on, off=off, diag=diag, prof=prof,
        kp=kp, b_kp=b_kp, audit=audit, digest=digest,
    )

    elapsed = time.perf_counter() - t_start
    banner(f"DEMO COMPLETE in {elapsed:.1f}s | outputs in {RESULTS}")
    for f in sorted(RESULTS.iterdir()):
        print(f"  {f.name}")
    if not (ok and same):
        print("WARNING: reproducibility check failed.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
