# Stage 6 — Full Simulation Integrity Audit & Energy Accounting Validation

## 1. Executive Summary

- **Overall assessment — VERIFIED (with documented architectural limitations):** Following targeted accounting and boundary fixes plus feeder topology/capacity validation, the Digital Twin simulation, `EnergyManagementEnv` accounting, six-agent MAPPO runtime (`artifacts/marl/mappo_final.pt`), and Stage 6 controlled validation suite are internally consistent, deterministic under fixed seeds, and verified across all 7 controlled scenarios (`0` post-projection constraint violations, `0` MAPPO inference errors).
- **Critical bugs found and fixed — VERIFIED:**
  1. **Completed-step vs. next-hour generation mismatch (`sim/engine.py`, `sim/static/twin.js`):** `Engine._close_hour()` placed next-hour (`h1`) `generation` and `env.renewable_available` into `mappo_frame` while `completed_step` reported completed-hour (`h0`) `renewable_used`. On hours such as `11:00–18:00 UTC`, displayed `renewable_used` exceeded displayed `renewable_generation` / `renewable_availability_kwh` (e.g., `39.92 kWh` used vs `37.97 kWh` displayed at `11:00 UTC`). Fixed in `sim/engine.py` and `sim/static/twin.js`.
  2. **Hardcoded renewable pool in `MAPPOController.advance()` (`sim/mappo_runtime.py`):** `advance()` ignored dynamic `renewable_available` / `renewable_available_next` (defaulting to `100.0` kWh) and called `observe()` twice consecutively. Fixed while preserving backward-compatible defaults.
  3. **`hour_sessions` boundary attribution (`sim/engine.py`):** Because `_drain()` runs before `_close_hour()` when `self.now == h1`, sessions unqueuing at exact `h1` were recorded under `[h0, h1)` and then discarded. Fixed to record only `h0 <= s.connect < h1` for `h0` and retain `s.connect >= h1` for `[h1, h2)`.
- **Key structural findings:**
  - **Connected vs. separate systems:** In the live Digital Twin (`sim/engine.py`), `SyntheticInfrastructure.generation(timestamp)` is connected to `EnergyManagementEnv.renewable_available`, and simulated EV charging sessions produce `actual_by_station` passed to MAPPO. Offline MARL training/experiment runners (`marl/train_mappo.py`, `marl/hurdle_experiment.py`, `marl/factorial_experiment.py`) use fixed scenario `renewable_available` inputs instead.
  - **MAPPO observation normalization invariance:** Because `normalize_observations=True` divides `renewable_available` by `max(renewable_available, 1.0)` and `remaining_grid_capacity` by `max(grid_capacity, 1.0)`, raw actor fractions from `artifacts/marl/mappo_final.pt` are invariant to `renewable_available >= 1.0` and to `grid_capacity >= 1.0` when `current_grid_load == 0`, while responding to demand changes, `renewable_available < 1.0`, and `current_grid_load > 0`.

---

## 2. Files Modified and Created

### Modified Files
- `marl/environment.py`: Added non-breaking energy accounting breakdown keys to `step()` `info` (`unallocated_renewable`, `unused_renewable_available`, `curtailed_allocated_renewable`, `curtailed_allocated_grid`, `realized_grid_load`, `grid_utilization`, `grid_allocated_utilization`, `station_utilization_by_station`). Rewards, observations, action projection, and all existing `info` keys were left unchanged.
- `marl/hurdle_experiment.py`: Stored `last_probabilities` on `HurdleForecastAdapter` during `forecast()` so Stage 6 logging captures Hurdle classifier charge probabilities without modifying predictions.
- `sim/mappo_runtime.py`: Updated `MAPPOController.advance()` to accept optional `renewable_available`, `renewable_available_next`, and `current_grid_load_next`, removed the duplicate `observe()` call, and returned completed-step `renewable_available` alongside `next_hour_renewable_availability_kwh`.
- `sim/infrastructure.py`:
  - Added explicit `rated_kw` and `capacity_kwh` on every feeder (`solar-demo-to-substation`: `60.0 kW`, `wind-demo-to-substation`: `40.0 kW`, `substation-to-<station_id>`: station rated capacity or `350.0 kW` fallback when station metadata omits ratings).
  - Added `solar_kw`, `wind_kw`, `renewable_generation_kw`, and `timestep_hours` to `SyntheticInfrastructure.generation()`.
  - Added `validate_topology()` and `validate_hourly_flows()`, and added `rated_kw`, `capacity_kwh`, `utilization`, and `within_capacity` to `hourly_feeder_flows()`.
- `sim/engine.py`:
  - Included reconciled accounting fields and `infrastructure_validation` in `strategy_step` metrics.
  - Fixed `hour_sessions` boundary filtering in `_close_hour()` (`h0 <= s.connect < h1` and retaining `s.connect >= h1`).
  - Aligned `mappo_frame["generation"]` and `mappo_frame["renewable_availability_kwh"]` with the completed hour (`h0`) when `completed_status["available"]` is `True`, while exposing `next_hour_generation` and `next_hour_renewable_availability_kwh` for `h1`.
- `sim/static/twin.js`: Updated `extractEnergyData()` to prefer `completed.generation` and `completed.renewable_available` when `completedStep` is `true`.

### Created Files
- `marl/stage6_validation.py`: Reproducible 7-scenario Stage 6 validation runner, MAPPO policy responsiveness probe suite, non-overwrite guard (`FileExistsError` when `overwrite=False`), and CSV/JSON/Markdown experiment logger.
- `test_stage6_audit.py`: Automated Stage 6 validation and regression test suite covering energy accounting, grid/feeder/station constraints, renewable generation determinism and day/night bounds, EV charging/port occupancy/hour-boundary invariants, MAPPO 6-agent integrity and no-fallback behavior, and experiment reproducibility/reconciliation.
- `artifacts/marl/stage6_validation/`:
  - `experiment_metadata.json`
  - `hourly_metrics.csv`
  - `station_metrics.csv`
  - `validation_summary.json`
  - `stage6_validation_report.md`

---

## 3. Energy Accounting Equations (`VERIFIED`)

Every quantity in `EnergyManagementEnv` (`marl/environment.py`) is energy per one-hour timestep (`kWh`). For each station $i$ and timestep $t$:

1. **Requested vs. Projected/Allocated Energy:**
   - Raw request: $r_i^{\text{req}} = \alpha_{i,0} C_i,\; g_i^{\text{req}} = \alpha_{i,1} C_i$ with $\alpha_{i,\cdot} \in [0, 1]$.
   - Station projection limit: $L_i = \min(\hat{D}_i, C_i)$; $(r_i^{(1)}, g_i^{(1)})$ scales $(\min(r_i^{\text{req}}, L_i), \min(g_i^{\text{req}}, L_i))$ proportionally if their sum exceeds $L_i$.
   - Renewable budget projection: $r_i^{\text{alloc}} = r_i^{(1)} \cdot \min\!\left(1, \frac{R_{\text{avail}}}{\sum_j r_j^{(1)}}\right)$ so $\sum_i r_i^{\text{alloc}} \le R_{\text{avail}}$.
   - Grid budget projection: $G_{\text{rem}} = \max(G_{\text{cap}} - G_{\text{base}}, 0)$ and $g_i^{\text{alloc}} = g_i^{(1)} \cdot \min\!\left(1, \frac{G_{\text{rem}}}{\sum_j g_j^{(1)}}\right)$ so $G_{\text{base}} + \sum_i g_i^{\text{alloc}} \le G_{\text{cap}}$.
   - Total allocated dispatch: $A_i = r_i^{\text{alloc}} + g_i^{\text{alloc}} \le L_i \le C_i$. (`allocations[i]["delivered_energy"]` in `env.py` equals $A_i$, which is *allocated* energy prior to actual demand realization.)

2. **Realized Served, Unserved, Used, and Curtailed/Unused Energy:**
   - Actual served: $S_i = \min(A_i, D_i)$
   - Unserved demand: $U_i = \max(D_i - A_i, 0)$
   - Allocated-but-unused energy: $W_i = \max(A_i - D_i, 0)$
   - Renewable-first realized attribution:
     $$r_i^{\text{used}} = \min(r_i^{\text{alloc}}, D_i), \qquad g_i^{\text{used}} = \min\!\big(g_i^{\text{alloc}}, \max(D_i - r_i^{\text{alloc}}, 0)\big)$$
   - Verified conservation identities:
     - $D_i = S_i + U_i$
     - $S_i = r_i^{\text{used}} + g_i^{\text{used}}$
     - $A_i = r_i^{\text{alloc}} + g_i^{\text{alloc}} = S_i + W_i$
     - $W_i = (r_i^{\text{alloc}} - r_i^{\text{used}}) + (g_i^{\text{alloc}} - g_i^{\text{used}})$
     - $R_{\text{avail}} = \sum_i r_i^{\text{used}} + (R_{\text{avail}} - \sum_i r_i^{\text{alloc}}) + \sum_i (r_i^{\text{alloc}} - r_i^{\text{used}})$
     - $0 \le r_i^{\text{used}} \le r_i^{\text{alloc}}$, $\sum_i r_i^{\text{used}} \le R_{\text{avail}}$, $0 \le g_i^{\text{used}} \le g_i^{\text{alloc}}$, $G_{\text{base}} + \sum_i g_i^{\text{used}} \le G_{\text{cap}}$, $S_i \le A_i \le C_i$.

---

## 4. Infrastructure, Renewables, and EV Lifecycle Audit Summary

- **Grid substation (`substation-demo`, 350 kW):**
  - Grid import (`current_grid_load + sum(grid_allocated) <= 350.0 kWh/h`) is **VERIFIED** (enforced in `EnergyManagementEnv`).
  - Combined substation throughput (`renewable_used + grid_used <= 350.0 kW`) is **PARTIALLY IMPLEMENTED** (validated and flagged post-step in `validate_hourly_flows()`, not enforced in `EnergyManagementEnv`).
- **Distribution feeders:** Topology references, endpoint integrity, rated capacities, and post-step flow bounds are **VERIFIED** via `validate_topology()` and `validate_hourly_flows()`. Independent feeder thermal bottlenecks tighter than station capacity are **NOT IMPLEMENTED** inside MAPPO's action projection.
- **Renewable generation (`SOLAR_RATED_KW = 60.0`, `WIND_RATED_KW = 40.0`):** **VERIFIED** — deterministic for any timestamp, solar is `0.0` outside `[06:00, 20:00)` `Europe/Paris`, wind stays within `[10.0, 24.0]` kW/kWh, and `solar_kwh == solar_kw * 1.0`, `wind_kwh == wind_kw * 1.0`.
- **EV charging and port occupancy:** **VERIFIED** over 12 simulated hours (`960` ticks): `0 <= occupied_ports <= port_count`, `n_charging == sum(occupied_ports)`, single-station exclusivity per charging vehicle, charging begins only after trip arrival, and departure occurs upon `s.end <= now`. Feedback from `unserved_energy > 0` back into session throttling/durations is **NOT IMPLEMENTED**.

---

## 5. MAPPO Checkpoint and Policy Responsiveness (`VERIFIED`)

- **Checkpoint hash (`artifacts/marl/mappo_final.pt`):** Unchanged before and after all runs:
  `EED3B3D45D899B013083443B588F3F44FD633ECCD27AA502E7B2D4497AEA067E`
- **Configuration:** 6 agents, 6-dimensional observations (`OBSERVATION_FIELDS`), 2-dimensional actions (`renewable`, `grid`), `normalize_observations=True`, no proportional fallback.
- **Controlled responsiveness probes (`artifacts/marl/stage6_validation/validation_summary.json`):**
  - Increased demand (`40 -> 90` kWh/station): max action delta `0.2095` (**responsive**)
  - Low demand (`40 -> 5` kWh/station): max action delta `0.2339` (**responsive**)
  - Zero renewable (`100 -> 0` kWh): max action delta `0.0668` (**responsive**)
  - Reduced (`20` kWh) and high (`250` kWh) renewable: max action delta `0.0000` (**invariant due to `renewable_available / max(renewable_available, 1.0)`**)
  - Reduced grid capacity (`350 -> 150` kWh, `current_grid_load = 0`): max action delta `0.0000` (**invariant due to `remaining_grid_capacity / max(grid_capacity, 1.0)`**)
  - High current grid load (`250` kWh on `350` kWh capacity): max action delta `0.0594` (**modestly responsive**)

---

## 6. Controlled Scenario Results (`seed = 2026`, `horizon = 24h`)

| Scenario | Demand (kWh) | Forecast (kWh) | Ren Avail (kWh) | Ren Alloc (kWh) | Grid Alloc (kWh) | Served (kWh) | Unserved (kWh) | Unused Ren (kWh) | Peak Grid (kWh) | Violations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `normal_demand_normal_renewable` | 7811.57 | 4664.61 | 563.11 | 525.37 | 2829.23 | 3284.48 | 4527.10 | 56.53 | 252.07 | 0 |
| `high_ev_demand` | 19528.93 | 6154.64 | 563.11 | 531.56 | 3801.33 | 4279.41 | 15249.52 | 52.89 | 300.83 | 0 |
| `low_renewable_generation` | 7811.57 | 4664.61 | 112.62 | 112.62 | 2829.23 | 2906.08 | 4905.49 | 6.93 | 252.07 | 0 |
| `high_renewable_generation` | 7811.57 | 4664.61 | 1372.38 | 1152.33 | 2829.23 | 3872.89 | 3938.68 | 246.14 | 249.25 | 0 |
| `reduced_grid_availability` | 7811.57 | 4664.61 | 563.11 | 525.37 | 2057.99 | 2515.97 | 5295.60 | 56.53 | 350.00 | 0 |
| `simultaneous_demand_spikes` | 8952.94 | 4984.43 | 563.11 | 525.37 | 3041.04 | 3458.20 | 5494.74 | 58.56 | 280.16 | 0 |
| `stations_approaching_capacity` | 14462.40 | 5988.95 | 563.11 | 552.85 | 3441.64 | 3994.49 | 10467.91 | 10.27 | 210.46 | 0 |

---

## 7. Verification Results (Run After Final Edit)

- **Full test suite (`pytest -q`):** `142 passed, 1 skipped` in `64.56s` (the 1 skipped test is the pre-existing module-level skip in `test_sim_forecast.py`).
- **Python compilation (`py_compile`):** Passed (`exit 0`).
- **JavaScript syntax (`node --check sim\static\twin.js`):** Passed (`exit 0`).
- **Patch hygiene (`git diff --check`):** Passed (`exit 0`).
- **Live FastAPI + WebSocket verification (`uvicorn sim.server:app`):** Verified `/`, `/twin`, `/health`, `/api/meta`, and live `/ws` stream (`hello`, `positions`, and completed `hour` frames reconciled; `154` messages received). Browser UI visual rendering was not opened in a browser.
- **Git status:** All changes remain uncommitted in the working tree (`marl` branch).

---

## 8. PowerShell Startup Command and URL

```powershell
$env:PYTHONPATH = "d:\France-Research-work\.venv\Lib\site-packages;d:\France-Research-work"
C:\Users\ashis\AppData\Local\Python\pythoncore-3.14-64\python.exe -m uvicorn sim.server:app --host 127.0.0.1 --port 8008
```

- **Primary URL:** `http://127.0.0.1:8008/` (alias: `http://127.0.0.1:8008/twin`)
