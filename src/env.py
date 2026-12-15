"""TankFleetEnv - Gymnasium MDP for downstream lubricants & industrial greases replenishment.

An Egyptian blending plant & central warehouse (blending imported US base oils and additives into
finished PCMO, HDDO, industrial oils, and greases) replenishes N regional distributor / dealer
depots with T dedicated outbound distribution trucks over an H-day horizon (1 step = 1 operational
day). The environment implements:

* strict causal step order (dispatch -> dealer off-take -> arrivals -> corridor traffic/clocks -> reward),
* an optional physical distributor warehouse receiving-cap interlock (``mask_overflow``) that downsizes
  or cancels dispatches exceeding available receiving space (accounting for stock already in transit),
* action-independent stochasticity: daily dealer off-take and freight corridor congestion are drawn
  from ``self.np_random`` in a fixed order independent of actions so every policy faces identical
  realisations per seed,
* full operational KPI tracking (order fulfilment, distributor stockouts, rejected loads / dock
  overflow, freight cost, late replenishments after stockout, outbound fleet utilisation).

Note: Internal class name ``TankFleetEnv`` and all MDP math / RNG calls are preserved verbatim for
checkpoint compatibility with pre-trained weights in ``artifacts/``.
"""
from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import FRACS, make_cfg

# Reward coefficients (strictly invariant)
R_SERVED = 0.10
R_UNMET = 0.40
R_STOCKOUT = 3.0
R_OV_UNITS = 0.60
R_OV_INC = 4.0
R_LATE = 1.0


class TankFleetEnv(gym.Env):
    """Downstream lubricants & greases replenishment and outbound distribution fleet MDP.

    Observation (Box[0,1], dim 4N+T+2):
        level/cap (N) | 4*ema/cap (N) | inbound/cap (N) | days-of-cover/10 (N) | busy/max_busy (T) |
        corridor congestion flag (1) | t/H (1)
    Action (MultiDiscrete([N+1, |FRACS|] * T)):
        per outbound truck k: (target in {0=hold at blending plant, 1..N=distributor depot},
        qty_idx in {0..|FRACS|-1})
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg: dict | None = None, mask_overflow: bool = True):
        super().__init__()
        self.cfg = make_cfg() if cfg is None else make_cfg(**cfg)
        self.mask_overflow = bool(mask_overflow)

        self.H = int(self.cfg["horizon"])
        self.capacity = np.asarray(self.cfg["capacity"], dtype=np.float64)
        self.mean_demand = np.asarray(self.cfg["mean_demand"], dtype=np.float64)
        self.distance = np.asarray(self.cfg["distance"], dtype=np.float64)
        self.payload = np.asarray(self.cfg["payload"], dtype=np.float64)
        self.N = len(self.capacity)
        self.T = len(self.payload)
        assert len(self.mean_demand) == self.N and len(self.distance) == self.N

        self.speed = float(self.cfg["speed"])
        self.cong_mult = tuple(float(m) for m in self.cfg["cong_mult"])
        self.max_busy = 2 * max(self._one_way_days(i, self.cong_mult[1]) for i in range(self.N))

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(4 * self.N + self.T + 2,), dtype=np.float32
        )
        self.action_space = spaces.MultiDiscrete([self.N + 1, len(FRACS)] * self.T)

        self._reset_state()

    # ------------------------------------------------------------------ helpers
    def _one_way_days(self, i: int, mult: float) -> int:
        return max(1, int(math.ceil(self.distance[i] * mult / self.speed)))

    def _reset_state(self) -> None:
        self.t = 0
        self.level = np.zeros(self.N)
        self.ema = self.mean_demand.copy()
        self.busy = np.zeros(self.T, dtype=np.int64)
        self.cong = 0
        self.phi = np.zeros(self.N)
        self.shipments: list[dict] = []
        self._prev_stocked = np.zeros(self.N, dtype=bool)
        self.kpi = self._empty_kpis()

    def _empty_kpis(self) -> dict:
        return {
            "reward": 0.0,
            "demand": 0.0,
            "served": 0.0,
            "unmet": 0.0,
            "stockout_tank_days": 0,          # distributor stockout / backorder depot-days
            "stockout_events": 0,             # distinct distributor stockout episodes
            "overflow_incidents": 0,          # rejected-load / receiving-dock overflow incidents
            "overflow_volume": 0.0,           # rejected / over-capacity volume (kL)
            "transport_cost": 0.0,            # outbound freight & dispatch cost
            "late_deliveries": 0,             # late replenishments arriving after stockout
            "trips": 0,
            "km_travelled": 0.0,
            "volume_dispatched": 0.0,
            "downsized_dispatches": 0,
            "cancelled_dispatches": 0,
            "truck_busy_days": 0,
            "both_trucks_busy_days": 0,
            "congested_days": 0,
            "congested_trip_truck_days": 0,
            "dryout_days_no_idle_truck": 0,   # stockout days with zero idle trucks at plant
        }

    @property
    def inbound(self) -> np.ndarray:
        inb = np.zeros(self.N)
        for s in self.shipments:
            inb[s["tank"]] += s["qty"]
        return inb

    def _obs(self) -> np.ndarray:
        inb = self.inbound
        cover = (self.level + inb) / np.maximum(self.ema, 1e-6) / 10.0
        obs = np.concatenate(
            [
                self.level / self.capacity,
                (self.ema / self.capacity) * 4.0,
                inb / self.capacity,
                cover,
                self.busy / float(self.max_busy),
                [float(self.cong)],
                [self.t / float(self.H)],
            ]
        )
        return np.clip(obs, 0.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._reset_state()
        lo, hi = self.cfg.get("init_fill", (0.4, 0.9))
        self.level = self.np_random.uniform(lo, hi, size=self.N) * self.capacity
        self.phi = self.np_random.uniform(0.0, 2.0 * np.pi, size=self.N)
        return self._obs(), {"start_level": self.level.copy()}

    def step(self, action):
        action = np.asarray(action, dtype=np.int64).reshape(-1)
        assert action.shape[0] == 2 * self.T, f"bad action shape {action.shape}"
        start_level = self.level.copy()
        cong_at_dispatch = int(self.cong)
        mult = self.cong_mult[self.cong]

        # ---- 1. outbound dispatch & warehouse receiving-cap interlock ------------
        trip_cost = 0.0
        dispatches: list[dict] = []
        busy_at_start = self.busy.copy()
        for k in range(self.T):
            target = int(action[2 * k])
            fi = int(np.clip(action[2 * k + 1], 0, len(FRACS) - 1))
            if self.busy[k] > 0 or target <= 0 or target > self.N:
                continue
            i = target - 1
            requested = FRACS[fi] * self.payload[k]
            downsized = False
            if self.mask_overflow:
                room = self.capacity[i] - self.level[i] - self.inbound[i]
                safe = [f for f in range(fi, -1, -1) if FRACS[f] * self.payload[k] <= room + 1e-9]
                if not safe:
                    self.kpi["cancelled_dispatches"] += 1
                    dispatches.append(
                        {"truck": k, "tank": i, "requested": requested, "qty": 0.0, "eta": 0,
                         "cost": 0.0, "status": "cancelled"}
                    )
                    continue
                downsized = safe[0] != fi
                fi = safe[0]
            qty = FRACS[fi] * self.payload[k]
            ow = self._one_way_days(i, mult)
            self.busy[k] = 2 * ow
            self.shipments.append({"truck": k, "tank": i, "qty": qty, "eta": ow})
            km = 2.0 * self.distance[i] * mult
            cost = self.cfg["cost_per_km"] * km + self.cfg["fixed_trip_cost"]
            trip_cost += cost
            self.kpi["trips"] += 1
            self.kpi["km_travelled"] += km
            self.kpi["volume_dispatched"] += qty
            self.kpi["downsized_dispatches"] += int(downsized)
            self.kpi["congested_trip_truck_days"] += int(2 * ow) if self.cong else 0
            dispatches.append(
                {"truck": k, "tank": i, "requested": requested, "qty": qty, "eta": ow, "cost": cost,
                 "status": "downsized" if downsized else "dispatched"}
            )

        # ---- 2. stochastic daily dealer off-take (action-independent RNG) --------
        season = 1.0 + 0.2 * np.sin(2.0 * np.pi * self.t / 7.0 + self.phi)
        demand = np.maximum(
            0.0, self.np_random.normal(self.mean_demand * season, 0.25 * self.mean_demand)
        )
        served = np.minimum(demand, self.level)
        unmet = demand - served
        self.level = self.level - served
        stocked_out = unmet > 1e-6
        self.ema = 0.8 * self.ema + 0.2 * demand

        # ---- 3. outbound truck arrivals & receiving-dock unloading priority ------
        for s in self.shipments:
            s["eta"] -= 1
        arriving = [s for s in self.shipments if s["eta"] <= 0]
        self.shipments = [s for s in self.shipments if s["eta"] > 0]
        arriving.sort(key=lambda s: self.level[s["tank"]])
        ov_units, ov_inc, late = 0.0, 0, 0
        arrivals: list[dict] = []
        for s in arriving:
            i = s["tank"]
            accepted = min(s["qty"], self.capacity[i] - self.level[i])
            self.level[i] += accepted
            excess = s["qty"] - accepted
            if excess > 1e-6:
                ov_units += excess
                ov_inc += 1
            was_late = bool(stocked_out[i])
            late += int(was_late)
            arrivals.append(
                {"truck": s["truck"], "tank": i, "qty": s["qty"], "accepted": accepted,
                 "excess": excess, "late": was_late}
            )

        # ---- 4. highway freight corridor Markov chain & truck clocks -------------
        u = self.np_random.random()
        if self.cong == 0:
            self.cong = 1 if u < self.cfg["p_to_cong"] else 0
        else:
            self.cong = 0 if u < self.cfg["p_to_free"] else 1
        self.busy = np.maximum(0, self.busy - 1)
        self.t += 1

        # ---- 5. operational reward -----------------------------------------------
        reward = (
            R_SERVED * served.sum()
            - R_UNMET * unmet.sum()
            - R_STOCKOUT * float(stocked_out.sum())
            - trip_cost
            - R_OV_UNITS * ov_units
            - R_OV_INC * ov_inc
            - R_LATE * late
        )

        # ---- KPI book-keeping ----------------------------------------------------
        busy_today = np.array([(busy_at_start[k] > 0) or any(d["truck"] == k and d["qty"] > 0
                                                              for d in dispatches)
                               for k in range(self.T)])
        k = self.kpi
        k["reward"] += float(reward)
        k["demand"] += float(demand.sum())
        k["served"] += float(served.sum())
        k["unmet"] += float(unmet.sum())
        k["stockout_tank_days"] += int(stocked_out.sum())
        k["stockout_events"] += int((stocked_out & ~self._prev_stocked).sum())
        k["overflow_incidents"] += int(ov_inc)
        k["overflow_volume"] += float(ov_units)
        k["transport_cost"] += float(trip_cost)
        k["late_deliveries"] += int(late)
        k["truck_busy_days"] += int(busy_today.sum())
        k["both_trucks_busy_days"] += int(busy_today.all())
        k["congested_days"] += int(cong_at_dispatch)
        k["dryout_days_no_idle_truck"] += int(bool(stocked_out.any()) and bool((busy_at_start > 0).all()))
        self._prev_stocked = stocked_out.copy()

        terminated = self.t >= self.H  # finite horizon; time is part of the state
        info: dict[str, Any] = {
            "day": self.t,
            "start_level": start_level,
            "end_level": self.level.copy(),
            "congested": cong_at_dispatch,
            "dispatches": dispatches,
            "arrivals": arrivals,
            "demand": demand,
            "served": served,
            "unmet": unmet,
            "stocked_out": stocked_out,
            "ov_units": ov_units,
            "ov_inc": ov_inc,
            "late": late,
            "trip_cost": trip_cost,
            "busy_after": self.busy.copy(),
        }
        if terminated:
            info["kpis"] = self.episode_kpis()
        return self._obs(), float(reward), terminated, False, info

    def episode_kpis(self) -> dict:
        k = dict(self.kpi)
        k["fulfilment_pct"] = 100.0 * k["served"] / max(k["demand"], 1e-9)
        k["stockout_rate_pct"] = 100.0 * k["stockout_tank_days"] / float(self.N * max(self.t, 1))
        k["fleet_utilisation_pct"] = 100.0 * k["truck_busy_days"] / float(self.T * max(self.t, 1))
        return k
