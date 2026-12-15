# Operational Verification Summary — Egyptian Lubricants & Industrial Greases Outbound Dispatch (DSAI 402)

**Prepared for:** Amr Shalaby, Co-Founder of Rihnoil Egypt (Domain Mentor — Egyptian Lubricants & Industrial Greases Blending & Distribution)  
**System:** AI Outbound Dispatch Advisor (PPO, checkpoint `ppo_masked_seed0.zip`) with Distributor Warehouse Receiving-Cap Interlock  
**Operational Network:** Egyptian Blending Plant & Central Warehouse (imported US base oils & additives blended into PCMO, HDDO, industrial oils, and food-grade/industrial greases) supplying 3 Regional Distributor Depots via 2 Outbound Distribution Trucks (`80 kL` & `50 kL` bulk/palletized)  
**Verification Scope:** 100 unseen 30-day operating months (nominal) + 250 stress-test months across 5 distribution regimes  
**Reproducibility Fingerprint (SHA-256):** `02c0166361ab0d95`

---

## 1. Executive Summary

Across **100 unseen 30-day operating months** supplying our 3 regional hubs — **Distributor 1 (PCMO/Automotive Hub - 40 km, 120 kL cap)**, **Distributor 2 (Heavy-Duty/Fleet Hub - 90 km, 90 kL cap)**, and **Distributor 3 (Industrial & Grease Hub - 150 km, 70 kL cap)** — the AI dispatch advisor outperforms both a standard 50% stock-cover reorder rule and a calibrated 90% reorder rule while maintaining **zero rejected loads / dock overflow (0.00 kL rejected)**:

| Operational KPI (30-Day Month Avg) | Standard 50% Rule | Calibrated 90% Rule | AI Dispatcher (Prod, Seed 0) | AI Dispatcher (3-Seed Avg) |
|---|---:|---:|---:|---:|
| **Dealer Order Fulfilment (Service Level)** | 97.11% | 97.08% | **98.22%** | **98.31%** |
| **Distributor Stockout Rate (% Depot-Days)** | 5.23% | 4.86% | **3.63%** | **3.55%** |
| **Stockout Events / Month** | 3.45 | 3.15 | **2.51** | **2.43** |
| **Late Replenishments After Stockout / Month** | 3.40 | 3.11 | **2.50** | **2.41** |
| **Rejected Loads / Dock Overflow (kL / Month)** | 0.00 kL | 0.00 kL | **0.00 kL** | **0.00 kL** |
| **Outbound Freight Cost / Month** | 23.12 | 24.68 | 24.79 | 24.86 |
| **Outbound Trips / Month** | 19.05 | 20.21 | 20.95 | 20.84 |
| **Net Operational Score** | 46.99 | 46.61 | **56.31** | **57.00** |

* **Consistency across independent training runs (seeds 0, 1, 2):** Net score **57.00 ± 0.98** (min 56.31, max 58.13), demonstrating repeatable performance rather than a lucky training seed.
* **Net gain over the calibrated 90% rule:** **+1.14 percentage points** higher dealer order fulfilment, **-0.64** stockout events/month, **-0.61** late replenishments/month, and **+9.70** net score (**+20.8%**) for nearly identical outbound freight spend (+0.11/month).

---

## 2. Warehouse Receiving-Cap Interlock Verification

Before any outbound truck leaves the blending plant loading bay, a hard receiving-cap interlock checks each regional distributor's free warehouse space (`receiving cap - on-hand stock - stock already in transit`). Loads are automatically capped to the largest feasible bulk/palletized load tier, or held at the plant if no tier fits.

* **Production AI + Receiving-Cap Interlock ON:** **0.00 rejected loads/month (0.00 kL)** at **98.22%** dealer order fulfilment.
* **AI Without Interlock (penalty-only training):** **0.35 rejected loads/month (1.44 kL)** at 99.11% fulfilment — causing unnecessary return haulage and receiving-dock bottlenecks.
* **Operational Safety Warning:** Bypassing the interlock on the production AI triggers **16.59 rejected-load incidents / 330.2 kL per month**. The receiving-cap interlock is a mandatory, load-bearing control layer and must never be disabled in dispatch operations.

---

## 3. Stress-Test Resilience & Honest Operational Limits (50 Months per Regime)

Without retraining the AI or re-tuning the reorder rule, both were tested under real-world Egyptian logistics disruptions:

| Distribution Regime | Fleet Capacity Needed | Calibrated 90% Rule Fulfilment (Score) | AI Dispatcher Fulfilment (Score) | AI Fulfilment Gain |
|---|---:|---:|---:|---:|
| Nominal (Baseline Egyptian blending-plant-to-distributor lubricant demand & corridor flow) | 75.2% | 97.12% (47.84) | **98.27% (57.71)** | +1.15 pp |
| Demand +20% (Peak seasonal / commercial-fleet lubricant & grease demand surge (+20%)) | 90.3% | 91.70% (6.00) | **94.25% (30.57)** | +2.55 pp |
| Heavy congestion (Persistent highway freight bottleneck (p_to_cong=0.50, p_to_free=0.15)) | 87.1% | 94.19% (15.99) | **96.17% (32.67)** | +1.98 pp |
| Demand +20% & congestion (Compounded peak lubricant demand surge + freight corridor bottleneck) | 104.5% | 84.98% (-60.59) | **89.51% (-21.42)** | +4.53 pp |
| New layout (Restructured regional distributor network (new warehouse caps & distances)) | 66.3% | 99.05% (57.92) | **96.43% (35.13)** | -2.62 pp |

**Honest Operational Limits Flagged for Management:**
1. **Outbound Fleet Saturation Above 100% Capacity (`Demand +20% & congestion`):** Required outbound fleet utilization hits **104.5%** (both trucks locked in 2–6 day congested highway round trips). In the worst peak-stress month (seed `10003`), both policies incur heavy dealer backorders (AI: 83.53% fulfilment, 24 stockout depot-days vs. rule: 84.43%, 18 depot-days). **No dispatch software can fix a physical truck shortage** — peak-season relief requires a third outbound truck, larger trailer capacity, or off-peak night dispatches.
2. **Restructured Distributor Network (`New layout`):** When regional distributor warehouse caps and highway distances change, the zero-shot AI drops behind the simple reorder rule. Before going live on a redesigned distributor network, the AI must be retrained (~6 minutes on a standard office PC via `train.py`).
3. **Worst Nominal Months:** Even under baseline demand, persistent highway bottlenecks can tie up both trucks (e.g., seed `10093`: 17/30 congested days, AI 92.66% vs. rule 89.44%). On occasional congested months (e.g., seed `10020`), the tuned rule outperforms the AI (97.52% vs. 93.50%).

---

## 4. Sample 30-Day Outbound Dispatch Sheet Audit (`DEMO_SEED = 424242`)

Attached for line-by-line review by plant logistics and commercial management:
* **Table:** `results/dispatch_sheet_ppo_seed424242.csv` (daily distributor stock in **kL** and **%**, **days of cover**, highway **corridor traffic & multiplier 1.0x / 1.8x**, outbound truck dispatch tickets, receiving-cap downsizing notes, replenishments, stockouts, and rejected loads).
* **Visual Schedule:** `results/dispatch_schedule_ppo_seed424242.png` (distributor warehouse stock levels in kL + 2-truck Gantt chart).

**30-Day Totals on Episode Seed `424242`:**
* **AI Dispatcher:** **95.56%** dealer orders fulfilled, **6** stockout depot-days, **0.00 kL** rejected, **19** outbound trips, freight cost **24.72**, net score **32.42** (receiving-cap interlock safely capped 14 loads).
* **Calibrated 90% Rule (same 30 days):** 94.21% orders fulfilled, 11 stockout depot-days, 17 trips, net score 5.11.

---

## 5. IT & Compute Cost Footprint

* **Hardware Required:** Standard single-core office CPU (no GPU needed).
* **Model Footprint:** **496.8 KB** on disk (39,569 parameters, 154.6 KB in memory).
* **Decision Speed:** **0.225 ms** per daily dispatch plan (4,449 decisions/sec); a full 30-day simulation runs in **10.8 ms**.
