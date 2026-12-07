"""Reproducible, isolated warm-up history for the synthetic Paris demo."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from session_to_hourly import sessions_to_hourly
from . import synth

WARMUP_HOURS = 336
WARMUP_SEED = 2026
DEFAULT_EVALUATION_START = pd.Timestamp("2025-01-06T00:00:00Z")
SESSION_COLUMNS = (
    "source_dataset",
    "entity_id",
    "site",
    "region",
    "connect_time_utc",
    "charge_end_time_utc",
    "energy_kwh",
)


@dataclass(frozen=True)
class SyntheticWarmup:
    hourly: pd.DataFrame
    sessions: pd.DataFrame
    metadata: dict


def generate_synthetic_warmup(
    entity_ids,
    *,
    evaluation_start=DEFAULT_EVALUATION_START,
    seed=WARMUP_SEED,
) -> SyntheticWarmup:
    """Create 336 fully populated hourly rows ending before evaluation starts."""
    entities = tuple(map(str, entity_ids))
    if not entities or len(set(entities)) != len(entities):
        raise ValueError("Warm-up entity IDs must be non-empty and unique.")

    evaluation_start = pd.Timestamp(evaluation_start)
    if evaluation_start.tzinfo is None:
        raise ValueError("evaluation_start must be timezone-aware.")
    evaluation_start = evaluation_start.tz_convert("UTC").floor("h")
    history_start = evaluation_start - pd.Timedelta(hours=WARMUP_HOURS)
    last_generation_hour = evaluation_start - pd.Timedelta(hours=1)

    # Generate more than the required window so sessions starting near its
    # beginning are available, then retain only the requested station history.
    generated = synth.generate(
        days=15,
        end=last_generation_hour.tz_localize(None),
        seed=int(seed),
    )
    starts = pd.to_datetime(generated["connect_time_utc"], utc=True)
    ends = pd.to_datetime(generated["charge_end_time_utc"], utc=True)
    sessions = generated.loc[
        generated["entity_id"].astype(str).isin(entities)
        & (starts >= history_start)
        & (starts < evaluation_start)
        & (ends <= evaluation_start)
    ].copy()
    sessions = sessions.sort_values(
        ["entity_id", "connect_time_utc"]
    ).reset_index(drop=True)
    sessions = sessions.loc[:, SESSION_COLUMNS]

    hourly_observed = sessions_to_hourly(sessions)
    full_hours = pd.date_range(
        history_start, evaluation_start - pd.Timedelta(hours=1), freq="h"
    )
    rows = []
    for entity_id in entities:
        station = hourly_observed.loc[
            hourly_observed["entity_id"].astype(str) == entity_id
        ].set_index("hour")
        for hour in full_hours:
            value = (
                float(station.loc[hour, "kwh_allocated"])
                if hour in station.index
                else 0.0
            )
            rows.append(
                {
                    "source_dataset": "paris",
                    "entity_id": entity_id,
                    "site": entity_id,
                    "region": "France",
                    "hour": hour,
                    "kwh_allocated": value,
                }
            )
    hourly = pd.DataFrame(rows)
    metadata = {
        "source": "synthetic",
        "seed": int(seed),
        "history_start": history_start.isoformat(),
        "evaluation_start": evaluation_start.isoformat(),
        "hours_per_station": WARMUP_HOURS,
        "station_ids": list(entities),
        "overlaps_evaluation": False,
    }
    return SyntheticWarmup(hourly=hourly, sessions=sessions, metadata=metadata)
