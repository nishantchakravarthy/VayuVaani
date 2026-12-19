"""Local SQLite database: a history of stations, readings, forecast runs, forecasts and alerts.

The CSV and JSON files in reports/ hold the latest forecast for the app to show.
This database keeps every run, so the history can be queried later (for example,
how often a station reached Poor air last week, or when no station was reporting).

Tables
  stations       one row per monitoring station
  readings       hourly PM2.5 and PM10 per station (cleaned)
  forecast_runs  one row per refresh, with its outcome
  forecasts      48 hourly forecasts per station per run
  alerts         forecast hours where the chance of Poor air reached the alert level
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import Settings

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS stations (
    station_id   TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    lat          REAL NOT NULL CHECK (lat BETWEEN -90 AND 90),
    lon          REAL NOT NULL CHECK (lon BETWEEN -180 AND 180),
    provider     TEXT
);

CREATE TABLE IF NOT EXISTS readings (
    station_id   TEXT NOT NULL REFERENCES stations(station_id),
    time         TEXT NOT NULL,
    pm25         REAL CHECK (pm25 IS NULL OR (pm25 > 0 AND pm25 <= 999)),
    pm10         REAL CHECK (pm10 IS NULL OR (pm10 > 0 AND pm10 <= 999)),
    PRIMARY KEY (station_id, time)
);

CREATE TABLE IF NOT EXISTS forecast_runs (
    run_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at          TEXT NOT NULL,
    finished_at         TEXT,
    status              TEXT NOT NULL DEFAULT 'running'
                        CHECK (status IN ('running', 'ok', 'zero_stations', 'failed')),
    stations_reporting  INTEGER NOT NULL DEFAULT 0,
    message             TEXT
);

CREATE TABLE IF NOT EXISTS forecasts (
    run_id       INTEGER NOT NULL REFERENCES forecast_runs(run_id) ON DELETE CASCADE,
    station_id   TEXT NOT NULL REFERENCES stations(station_id),
    target_time  TEXT NOT NULL,
    horizon      INTEGER NOT NULL CHECK (horizon BETWEEN 1 AND 48),
    q10 REAL, q25 REAL, q50 REAL, q75 REAL, q90 REAL,
    aqi          INTEGER,
    category     TEXT,
    p_poor       REAL CHECK (p_poor IS NULL OR (p_poor BETWEEN 0 AND 1)),
    PRIMARY KEY (run_id, station_id, target_time)
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       INTEGER NOT NULL REFERENCES forecast_runs(run_id) ON DELETE CASCADE,
    station_id   TEXT NOT NULL REFERENCES stations(station_id),
    target_time  TEXT NOT NULL,
    category     TEXT NOT NULL,
    p_poor       REAL NOT NULL,
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_readings_time   ON readings(time);
CREATE INDEX IF NOT EXISTS idx_forecasts_st    ON forecasts(station_id, target_time);
CREATE INDEX IF NOT EXISTS idx_alerts_st_time  ON alerts(station_id, target_time);
"""


def db_path(settings: Settings) -> Path:
    p = settings.root / "data" / "vayuvaani.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def connect(settings: Settings) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path(settings), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")  # the app can read while a refresh writes
    return conn


def init_db(settings: Settings) -> None:
    with closing(connect(settings)) as conn:
        conn.executescript(SCHEMA)
        conn.commit()


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _ts(series: pd.Series) -> list[str]:
    return pd.to_datetime(series).dt.strftime("%Y-%m-%d %H:%M").tolist()


def save_stations(conn: sqlite3.Connection, stations: pd.DataFrame) -> None:
    rows = [(r.station_id, r.name, float(r.lat), float(r.lon), getattr(r, "provider", None))
            for r in stations.itertuples()]
    conn.executemany(
        """INSERT INTO stations (station_id, name, lat, lon, provider) VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(station_id) DO UPDATE SET name = excluded.name, lat = excluded.lat,
           lon = excluded.lon, provider = excluded.provider""", rows)


def save_readings(conn: sqlite3.Connection, history: pd.DataFrame) -> int:
    """Upsert cleaned hourly readings; a later, corrected value replaces an earlier one."""
    h = history.dropna(subset=["pm25"]) if "pm25" in history else history.iloc[0:0]
    if h.empty:
        return 0
    pm10 = h["pm10"] if "pm10" in h else pd.Series([None] * len(h), index=h.index)
    def clean(v):  # round first: 0.04 would become 0.0 and break the CHECK constraint
        if v is None or pd.isna(v):
            return None
        v = round(float(v), 1)
        return v if 0 < v <= 999 else None
    rows = list(zip(h["station_id"], _ts(h["time"]), map(clean, h["pm25"]), map(clean, pm10)))
    rows = [r for r in rows if r[2] is not None]
    conn.executemany(
        """INSERT INTO readings (station_id, time, pm25, pm10) VALUES (?, ?, ?, ?)
           ON CONFLICT(station_id, time) DO UPDATE SET pm25 = excluded.pm25, pm10 = excluded.pm10""", rows)
    return len(rows)


def start_run(conn: sqlite3.Connection) -> int:
    cur = conn.execute("INSERT INTO forecast_runs (started_at) VALUES (?)", (_now(),))
    return int(cur.lastrowid)


def finish_run(conn: sqlite3.Connection, run_id: int, status: str, stations_reporting: int = 0,
               message: str | None = None) -> None:
    conn.execute(
        "UPDATE forecast_runs SET finished_at = ?, status = ?, stations_reporting = ?, message = ? WHERE run_id = ?",
        (_now(), status, int(stations_reporting), (message or "")[:500] or None, run_id))


def save_forecast(conn: sqlite3.Connection, run_id: int, out: pd.DataFrame, alert_probability: float = 0.3) -> int:
    """Store one run's forecasts and raise an alert row for every hour at or above the alert level."""
    def col(name):
        return out[name] if name in out else pd.Series([None] * len(out), index=out.index)
    num = lambda v: None if v is None or pd.isna(v) else float(v)
    rows = list(zip([run_id] * len(out), out["station_id"], _ts(out["target_time"]), map(int, out["horizon"]),
                    map(num, col("pm25_q10")), map(num, col("pm25_q25")), map(num, col("pm25_q50")),
                    map(num, col("pm25_q75")), map(num, col("pm25_q90")),
                    [None if pd.isna(v) else int(v) for v in col("aqi_pm25")], col("category"),
                    map(num, col("p_poor_plus"))))
    conn.executemany(
        """INSERT OR REPLACE INTO forecasts (run_id, station_id, target_time, horizon, q10, q25, q50, q75, q90,
           aqi, category, p_poor) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", rows)
    conn.execute(
        """INSERT INTO alerts (run_id, station_id, target_time, category, p_poor)
           SELECT run_id, station_id, target_time, category, p_poor FROM forecasts
           WHERE run_id = ? AND p_poor >= ?""", (run_id, alert_probability))
    return len(rows)


def record(settings: Settings, stations: pd.DataFrame, history: pd.DataFrame | None,
           out: pd.DataFrame | None, status: str, message: str | None = None) -> int | None:
    """Write one refresh to the database in a single transaction.

    Never raises: the database is a history, and a problem writing it must not stop
    the forecast from reaching the app."""
    try:
        init_db(settings)
        with closing(connect(settings)) as conn:
            with conn:  # one transaction: commit on success, roll back on error
                save_stations(conn, stations)
                if history is not None:
                    save_readings(conn, history)
                run_id = start_run(conn)
                reporting = int(out["station_id"].nunique()) if out is not None and len(out) else 0
                if out is not None and len(out):
                    save_forecast(conn, run_id, out, settings.model.get("alert_probability", 0.3))
                finish_run(conn, run_id, status, reporting, message)
            return run_id
    except Exception as exc:  # pragma: no cover - logged, never fatal
        log.warning("Could not write the forecast history database (%s)", str(exc)[:120])
        return None


# ---------------------------------------------------------------- queries used by the app

def recent_runs(settings: Settings, limit: int = 20) -> list[dict]:
    init_db(settings)
    with closing(connect(settings)) as conn:
        rows = conn.execute(
            """SELECT run_id, started_at, finished_at, status, stations_reporting, message
               FROM forecast_runs ORDER BY run_id DESC LIMIT ?""", (limit,)).fetchall()
    return [dict(r) for r in rows]


def station_week(settings: Settings, days: int = 7) -> list[dict]:
    """For each station: readings stored, average and worst PM2.5, and alert hours in the last `days` days."""
    init_db(settings)
    with closing(connect(settings)) as conn:
        rows = conn.execute(
            """SELECT s.station_id, s.name,
                      COUNT(r.pm25)          AS hours_reported,
                      ROUND(AVG(r.pm25), 1)  AS avg_pm25,
                      MAX(r.pm25)            AS max_pm25,
                      (SELECT COUNT(DISTINCT a.target_time) FROM alerts a
                        WHERE a.station_id = s.station_id
                          AND a.target_time >= datetime('now', 'localtime', ?)) AS alert_hours
               FROM stations s
               LEFT JOIN readings r ON r.station_id = s.station_id
                     AND r.time >= datetime('now', 'localtime', ?)
               GROUP BY s.station_id, s.name
               ORDER BY avg_pm25 DESC""", (f"-{days} days", f"-{days} days")).fetchall()
    return [dict(r) for r in rows]


def prune(settings: Settings, keep_days: int = 60) -> None:
    """Keep the database small: drop runs and readings older than `keep_days`."""
    init_db(settings)
    with closing(connect(settings)) as conn:
        with conn:
            conn.execute("DELETE FROM forecast_runs WHERE started_at < datetime('now', 'localtime', ?)", (f"-{keep_days} days",))
            conn.execute("DELETE FROM readings WHERE time < datetime('now', 'localtime', ?)", (f"-{keep_days} days",))
