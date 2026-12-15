"""Headless (Agg) matplotlib figures for lubricants & industrial greases distribution
saved to results/ (and artifacts/ for training curves)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import DISTRIBUTOR_SHORT  # noqa: E402

DEPOT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
POLICY_COLORS = {"Random": "#9e9e9e", "Baseline (50%)": "#f4a261", "Baseline (tuned": "#e76f51",
                 "PPO": "#2a9d8f"}


def _pcolor(name: str) -> str:
    for k, v in POLICY_COLORS.items():
        if name.startswith(k):
            return v
    return "#264653"


def plot_dispatch_schedule(trace, env, path: Path, title: str) -> None:
    """Step chart of regional distributor warehouse stock (scaled to receiving cap) + outbound truck Gantt."""
    cap = np.asarray(env.unwrapped.cfg["capacity"], dtype=float)
    N, T, H = env.unwrapped.N, env.unwrapped.T, len(trace)
    days = np.arange(H + 1)
    fig, axes = plt.subplots(N + 1, 1, figsize=(13, 2.6 * (N + 1)), sharex=True, dpi=150)
    cong = [rec["congested"] for rec in trace]
    for i in range(N):
        ax = axes[i]
        dname = DISTRIBUTOR_SHORT[i] if N == len(DISTRIBUTOR_SHORT) else f"Dist {i + 1}"
        lvl = [trace[0]["start_level"][i]] + [rec["end_level"][i] for rec in trace]
        for d, c in enumerate(cong):
            if c:
                ax.axvspan(d, d + 1, color="#e63946", alpha=0.08, lw=0)
        ax.step(days, lvl, where="post", color=DEPOT_COLORS[i], lw=2, label="End-of-day stock")
        ax.axhline(cap[i], color="k", ls="--", lw=1, label=f"Warehouse cap {cap[i]:.0f} kL")
        for d, rec in enumerate(trace):
            for a in rec["arrivals"]:
                if a["tank"] == i:
                    ax.annotate("", xy=(d + 1, rec["end_level"][i]),
                                xytext=(d + 1, rec["end_level"][i] - a["accepted"]),
                                arrowprops=dict(arrowstyle="->", color="#2a9d8f", lw=1.5))
            if rec["stocked_out"][i]:
                ax.plot(d + 1, 0, "rx", ms=9, mew=2)
            if any(a["tank"] == i and a["excess"] > 1e-6 for a in rec["arrivals"]):
                ax.plot(d + 1, cap[i], "m^", ms=8)
        ax.set_ylim(0, cap[i] * 1.12)
        ax.set_ylabel(f"{dname}\n(kL)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=7, ncol=2)
    axg = axes[N]
    for k in range(T):
        for d, rec in enumerate(trace):
            for x in rec["dispatches"]:
                if x["truck"] == k and x["qty"] > 0:
                    axg.broken_barh([(d, 2 * x["eta"])], (k - 0.35, 0.7),
                                    facecolors=DEPOT_COLORS[x["tank"]], edgecolor="k", alpha=0.85)
                    axg.text(d + 0.1, k, f"D{x['tank'] + 1}\n{x['qty']:.0f}", fontsize=6, va="center")
    for d, c in enumerate(cong):
        if c:
            axg.axvspan(d, d + 1, color="#e63946", alpha=0.08, lw=0)
    pay = env.unwrapped.payload
    axg.set_yticks(range(T))
    axg.set_yticklabels([f"Truck {k}\n{pay[k]:.0f} kL" for k in range(T)])
    axg.set_ylim(-0.6, T - 0.4)
    axg.set_xlabel("Operational day (red shading = congested freight corridor; x = stockout; ^ = rejected load)")
    axg.set_xlim(0, H)
    axg.grid(alpha=0.3, axis="x")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_benchmark(summary: pd.DataFrame, path: Path) -> None:
    metrics = ["Total reward", "Order fulfilment %", "Stockout rate % (depot-days)",
               "Rejected load volume / episode (kL)", "Outbound freight cost / episode", "Trips / episode"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), dpi=150)
    for ax, m in zip(axes.ravel(), metrics):
        vals = summary[m].values
        cols = [_pcolor(p) for p in summary["Policy"]]
        err = summary["Reward std"].values if m == "Total reward" else None
        ax.bar(range(len(vals)), vals, color=cols, yerr=err, capsize=3)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(summary["Policy"], rotation=20, ha="right", fontsize=8)
        ax.set_title(m, fontsize=10)
        ax.grid(alpha=0.3, axis="y")
        for j, v in enumerate(vals):
            ax.text(j, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle("Nominal Lubricants & Greases Distribution Benchmark - 100 held-out test episodes", fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_robustness(rob: pd.DataFrame, path: Path) -> None:
    regimes = list(dict.fromkeys(rob["Regime"]))
    policies = list(dict.fromkeys(rob["Policy"]))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), dpi=150)
    w = 0.8 / len(policies)
    for ax, m in zip(axes, ["Total reward", "Order fulfilment %"]):
        for j, p in enumerate(policies):
            sub = rob[rob["Policy"] == p].set_index("Regime").loc[regimes]
            x = np.arange(len(regimes)) + j * w
            ax.bar(x, sub[m], w, label=p, color=_pcolor(p),
                   yerr=sub["Reward std"] if m == "Total reward" else None, capsize=2)
        ax.set_xticks(np.arange(len(regimes)) + w * (len(policies) - 1) / 2)
        ax.set_xticklabels(regimes, rotation=15, ha="right", fontsize=8)
        ax.set_title(m)
        ax.grid(alpha=0.3, axis="y")
        if m == "Order fulfilment %":
            ax.set_ylim(min(80, rob[m].min() - 2), 100.5)
    axes[0].legend(fontsize=8)
    fig.suptitle("Zero-Shot Stress Tests - Lubricants Distribution Regimes (50 episodes/regime, no retraining)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_safety(safety: pd.DataFrame, path: Path) -> None:
    metrics = ["Total reward", "Order fulfilment %", "Rejected-load incidents / episode",
               "Rejected load volume / episode (kL)"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), dpi=150)
    for ax, m in zip(axes, metrics):
        vals = safety[m].values
        ax.bar(range(len(vals)), vals, color=["#2a9d8f", "#e63946"][: len(vals)])
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(safety["Policy"], rotation=15, ha="right", fontsize=8)
        ax.set_title(m, fontsize=9)
        for j, v in enumerate(vals):
            ax.text(j, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Warehouse Receiving-Cap Interlock Verification: ON vs OFF (100 test episodes)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_calibration(table: pd.DataFrame, best_thr: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.errorbar(table["thr"], table["mean_reward"], yerr=table["std_reward"], marker="o", capsize=3)
    ax.axvline(best_thr, color="r", ls="--", label=f"best_thr = {best_thr:.2f}")
    ax.set_xlabel("Reorder-point threshold (distributor inventory position / receiving cap)")
    ax.set_ylabel("Mean episode reward (TUNE_SEEDS)")
    ax.set_title("Baseline stock-cover calibration on 50 validation episodes")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_training_curves(curves: dict, path: Path, window: int = 50) -> None:
    """curves: {label: DataFrame with columns r (episode reward), l (length), t}."""
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    for label, df in curves.items():
        steps = df["l"].cumsum().values
        r = df["r"].rolling(window, min_periods=1).mean().values
        ax.plot(steps, r, label=label, lw=1.4)
    ax.set_xlabel("Environment timesteps (all workers)")
    ax.set_ylabel(f"Episode reward (rolling mean, {window} eps)")
    ax.set_title("PPO Training Curves - Lubricants & Greases Outbound Dispatch")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
