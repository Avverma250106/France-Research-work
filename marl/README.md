# Station-level energy-management environment

This numerical MARL environment gives one agent control of each configured
station. It does not depend on the map. MAPPO training is a separate module and
does not change the physical environment or forecasting pipeline.

## Units and timestep

The environment timestep is **one hour**. Every energy quantity is consistently
expressed as **kWh per timestep**:

- Demand: kWh/timestep
- Renewable availability: kWh/timestep
- Total grid capacity and current grid load: kWh/timestep
- Remaining grid capacity: kWh/timestep
- Station capacity: kWh/timestep (an interval energy limit, not instantaneous
  kW charging power)
- Allocated, served, unused, and unserved energy: kWh/timestep

`current_grid_load` is energy already consumed within the current one-hour grid
budget. The allocation budget is
`max(total_grid_capacity - current_grid_load, 0)`.

## Basic use

```python
from marl import EnergyManagementEnv, MARLConfig
from marl.baseline import proportional_allocation

config = MARLConfig(
    station_ids=("A", "B"),
    station_capacities={"A": 100.0, "B": 200.0},
    renewable_availability=50.0,
    grid_capacity=200.0,
)
env = EnergyManagementEnv(config)
forecast = {"A": 80.0, "B": 150.0}
observations, reset_info = env.reset(
    current_demand={"A": 75.0, "B": 140.0},
    forecast=forecast,
    current_grid_load=20.0,
    forecast_source="model",
)
action = proportional_allocation(
    forecast,
    station_capacities=config.station_capacities,
    renewable_available=config.renewable_availability,
    grid_capacity=config.grid_capacity,
    current_grid_load=20.0,
)
rewards, terminated, info = env.step(
    action,
    forecast=forecast,
    actual_demand_next=lambda: {"A": 90.0, "B": 135.0},
    forecast_source="model",
)
```

Agents observe forecast demand at `t+1`, current demand at `t`, station
capacity, renewable availability, remaining grid capacity, and current grid
load. `normalize_observations=True` scales resources using the values active in
the current reset, including per-reset overrides.

Actions request renewable and grid allocations per station. The environment
clips each combined station allocation to its forecast demand and capacity,
then proportionally projects renewable and grid requests onto their respective
available budgets. Attempted excess requests are reported separately from
feasible allocations.

The actual next-demand provider must be a callable. It is invoked only after
the action has been projected. Reward penalizes **realized** unserved demand.
Forecast-unserved demand is reported separately. Actual energy served is capped
at actual demand; excess allocation is reported as unused/curtailed. Grid cost
uses allocated grid energy; the renewable reward uses renewable energy
actually used to serve demand.

## Forecast provenance

`PersistenceForecast` and `ModelForecast` are normal forecast sources.
`OracleForecast` is an evaluation upper-bound source only. Set
`allow_oracle_forecast=True` in `MARLConfig` only for that explicit experiment;
the environment otherwise rejects `forecast_source="oracle"`. The caller must
provide the matching source name to `reset()` and `step()`.

## Baseline

`proportional_allocation()` takes the same forecast, station capacities,
renewable availability, total grid capacity, and current grid load as the
environment. It allocates renewables first and then grid energy, with
demand-proportional redistribution around station capacity limits.

## Demo and tests

With the existing root model artifacts available:

```powershell
python -m marl.demo_environment
python -m pytest marl/tests -q
```

The demo is an **exploratory model-signal energy-management demonstration**,
not a validated forecast or trained MAPPO policy. It selects a proportional
action and retrieves synthetic next-hour actual demand lazily after action
projection.

## MAPPO training

Install project dependencies, then run the persistence-forecast training
example:

```powershell
python -m marl.train_mappo --episodes 200 --steps-per-episode 128 --seed 42
```

The default run uses the six demo stations, independent local actors, and a
centralized critic. Each actor is queried with only its own local observation;
the global concatenated observation is supplied only to the training critic.
`ForecastSource` adapters are supplied to the trainer; the
training API accepts either persistence or a caller-provided model forecast
adapter without importing forecasting internals. The CLI intentionally uses
persistence by default. Oracle forecasts are rejected for training.

The evaluator can run the trained policy deterministically and compare it with
the proportional baseline over the same scenario objects and forecast source.
This is an evaluation interface, not evidence that MAPPO outperforms the
baseline. Evaluation reports `peak_realized_grid_usage` from realized grid
energy used to serve demand, rather than grid energy merely allocated.

Checkpoints and run metadata are written beneath `artifacts/marl/`:
`mappo_final.pt`, periodic `mappo_episode_*.pt`, actor and critic state files,
and `training_config.json`. For a quick interaction/gradient/checkpoint smoke
test, run:

```powershell
python -m pytest marl/tests/test_mappo.py -q
```

## Exploratory existing-Hurdle inference

The simulator can load the existing real-trained Hurdle-XGBoost artifacts in
`exploratory_out_of_domain` mode without changing their weights or metadata.
The saved target contract is absent and is reported as `unknown`; output values
must not be described as validated T+1 forecasts or real-world validation.
`validated_forecast` mode is rejected unless artifact metadata independently
marks the forecast target contract as verified.

Synthetic Paris keeps the six original station/entity IDs. A fixed seed (2026)
generates 336 contiguous synthetic warm-up hours and corresponding sessions,
ending before the evaluation interval. This history is not read from the root
real-data warm-up files. Since these station entities are absent from the
training statistics, every station explicitly reports use of global fallback
statistics rather than station-specific statistics. The feature pipeline pins
the saved training category vocabulary so Paris and France indicators retain
their correct values for a single-category inference batch.

The Digital Twin passes these model outputs into the existing six-agent MAPPO
runtime for allocation. MAPPO weights, the independent proportional baseline,
environment constraints, and reward calculations remain unchanged.
The API and WebSocket frames expose the operating mode, target-contract status,
domain-shift warning, station/entity mapping, statistics provenance, and
forecast timestamp. The dashboard labels the outputs as exploratory.

`marl.hurdle_experiment` remains a training-capable research runner; do not run
its training CLI for this inference-only mode. The 2×2 evaluator reuses the
existing fixed MAPPO checkpoint and records the Hurdle model's exploratory
status and warning alongside its per-hour outputs. No significance or
performance claim follows from plumbing tests or synthetic scenarios.

## Paired 2x2 forecast/allocation evaluation

`marl.factorial_experiment` runs the four controlled conditions using the
existing deterministic MAPPO checkpoint (inference only):

| Forecast | Proportional allocation | MAPPO allocation |
|---|---|---|
| Persistence | A | B |
| Hurdle-XGBoost | C | D |

Within each seed, held-out synthetic session scenarios are generated once and
reused in all four cells. Each cell starts from a newly reset environment with
the same scenario state, renewable availability, grid capacity, station
capacities, and duration. Forecasts are produced online; scenario actuals are
revealed only by the environment after its action is selected. The recorded
forecast path is replayed for the paired allocation policy. Evaluation excludes
the fixed 336-hour model warm-up.

The evaluator writes per-hour/per-station, per-station, per-scenario, aggregate,
and paired-comparison CSVs plus configuration/checkpoint hashes and learning
diagnostic availability metadata. Confidence intervals are percentile bootstrap
intervals; no significance test or performance claim is made. Episode reward is
an evaluation outcome. Reward convergence and actor/critic training losses are
not available because this command does not train or fine-tune MAPPO.

Metric definitions are shared across cells: forecast bias is mean
`forecast - actual`; WAPE is `100 * sum(abs(forecast - actual)) / sum(actual)`
(undefined totals are blank); served percentage is `100 * served / actual`;
renewable utilization is renewable energy used divided by the shared renewable
availability; grid energy is actual grid energy used to serve demand; peak grid
load is the maximum hourly total grid energy used; unserved and unused energy
are summed kWh; episode reward is the sum of station rewards. Per-station
renewable utilization is left undefined because the environment has a shared
renewable pool rather than station-specific renewable budgets.

Example using the existing root artifacts in the explicit exploratory mode.
The evaluator generates its own synthetic 336-hour warm-up; it does not require
or consume root warm-up Parquets:

```powershell
python -m marl.factorial_experiment `
  --checkpoint artifacts/marl/mappo_final.pt `
  --model-artifact-directory artifacts `
  --seeds 42,43,44 `
  --scenarios 20 `
  --horizon 48 `
  --output-directory artifacts/marl/factorial_2x2
```

Outputs are created in a new directory; an existing output directory is never
overwritten. The command fails explicitly for missing/incompatible checkpoints
or hurdle artifacts and never invokes training. Synthetic demand results are
not real-world validation.
