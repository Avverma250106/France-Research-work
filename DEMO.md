# Paris Smart City Digital Twin — Demo guide

## Run it

```powershell
python -m uvicorn sim.server:app --port 8008
```

Open **http://localhost:8008**. `/twin` is an alias for the same Digital Twin.
Startup defaults to synthetic Paris stations and demand; neither station
discovery nor road routing requires Overpass. The saved forecasting artifacts
and six-agent MAPPO checkpoint are loaded as-is; startup does not train models.
`SIM_FORECAST_MODEL=auto` uses the saved Stage 10 synthetic-domain candidate
for synthetic Paris and the original model for other supported modes. Set
`SIM_FORECAST_MODEL=original` to force the original model. The candidate is
gitignored and must already exist under
`artifacts/forecast_improvements/stage10_synthetic_adaptation/`; the server
reports an explicit startup error rather than silently falling back if it is
missing or incompatible.

To explicitly start with real OpenStreetMap station geography, set
`$env:SIM_STATION_MODE = "osm"` before running the server. In REAL mode,
station discovery may require Overpass unless a valid local cache exists.

The map uses external basemap tiles when available. If tile requests fail, a
local schematic backdrop remains visible with simulation stations, vehicles,
and received routes. Synthetic station and demand modes are identified in the
Twin; no synthetic point should be presented as a verified physical charger.

## What the Twin shows

- The six controlled charging stations and demand sites.
- Vehicles moving along the routes supplied by the simulation.
- Live fleet and charging-session counts.
- MAPPO plans from the existing six-agent checkpoint; no proportional fallback
  is available in the Digital Twin.
- The forecasting model and its exploratory target-contract status.
- The selected model is identified in forecast metadata; the Stage 10
  candidate is specific to generated synthetic Paris demand and is not
  validated on measured Paris demand.
- Clearly labeled synthetic solar, wind, substation, feeder, and station assets.
  Their coordinates and deterministic generation profiles are model inputs, not
  real Paris infrastructure or measured renewable output.
- Modeled solar/wind generation constrained by the existing MAPPO renewable
  budget, and a synthetic grid capacity display.
- Station port occupancy and queued arrivals, using configured connector
  counts; completed feeder flows reflect renewable/grid energy actually used.
- Dashed next-hour requests, distinct from continuous completed allocations.
- Completed actual allocations, served energy, and unserved energy only after
  an environment step has executed. Before then, the energy panel reports that
  it is waiting for a completed result.
- Per-station demand, served/unserved energy, and renewable/grid energy used
  when the completed environment result supplies those fields.
- The renewable utilization and reward for the last completed step, separate
  from the forecast and plan for the next hour.

Energy values are kWh for one simulated one-hour step. Aggregate totals remain
aggregate values; they are not split among stations unless the environment
reports station-level results.

## Walkthrough

1. Start at the data-mode labels. The default is synthetic Paris stations and a
   synthetic demand profile; REAL OSM mode is explicitly selected at startup.
2. Select a station in the right-hand panel to emphasize its logical allocation
   links and inspect completed-step energy and port occupancy.
3. Use **Links on/off** to hide or show energy links and particles.
4. Use **Infrastructure on/off** to hide or show the synthetic assets and
   feeder geometry.
5. Observe the distinction between the next-hour MAPPO plan and the latest
   completed environment allocation/feeder flows.
6. Pan or zoom the map. All power-infrastructure locations and feeder routes
   are synthetic presentation geometry.

## Research and simulation limitations

- Synthetic demand is generated for the demonstration; it is not station
  telemetry or an untouched test evaluation.
- The saved model forecast is at the dataset's aggregate entity level. The
  controller distributes it across six stations by capacity; this is not
  historical station-specific demand.
- Live simulation errors are diagnostics, not research evaluation results.
- Vehicles advance by route distance at seeded 18–32 km/h speeds, keep the same
  identity while charging, and depart when their simulated session ends.
- Routes use the cached OSM road graph when available and a deterministic,
  connected synthetic street network otherwise. Fallback streets are not
  verified Paris roads and the simulation has no traffic model.
- Solar and wind output is a deterministic demonstration profile, not a
  forecast or measurement; the shared MAPPO renewable pool cannot attribute
  consumed renewable energy to an individual source.
- Port queues enforce configured connector counts, but do not model parking
  bays, traffic, battery state, or vehicle-specific energy delivery.
- The existing MAPPO checkpoint has six agents. The controlled station count
  must remain six unless the checkpoint is replaced.

## Useful checks

```powershell
Invoke-RestMethod http://localhost:8008/health
Invoke-RestMethod http://localhost:8008/api/meta
```

The health endpoint reports startup status and completed-allocation status;
`/api/meta` reports the selected geography, data sources, and station count.
