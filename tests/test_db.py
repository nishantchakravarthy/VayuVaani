"""The SQLite history database: schema, constraints, a full run, alerts and queries."""
import sqlite3

import pandas as pd
import pytest

from vayuvaani import db
from vayuvaani.config import Settings


@pytest.fixture
def settings(tmp_path):
    raw = {"paths": {"raw": "raw", "processed": "p", "events": "e.csv", "models": "m", "reports": "r"},
           "model": {"alert_probability": 0.3}}
    return Settings(raw=raw, root=tmp_path)


STATIONS = pd.DataFrame({"station_id": ["s1", "s2"], "name": ["Peenya", "Hebbal"],
                         "lat": [13.03, 13.04], "lon": [77.51, 77.59], "provider": ["CPCB", "KSPCB"]})


def _forecast(now):
    rows = []
    for sid, base in (("s1", 95.0), ("s2", 30.0)):
        for h in range(1, 4):
            rows.append({"station_id": sid, "target_time": now + pd.Timedelta(hours=h), "horizon": h,
                         "pm25_q10": base - 10, "pm25_q25": base - 5, "pm25_q50": base, "pm25_q75": base + 5,
                         "pm25_q90": base + 10, "aqi_pm25": int(base), "category": "Poor" if base > 90 else "Good",
                         "p_poor_plus": 0.6 if base > 90 else 0.0})
    return pd.DataFrame(rows)


def test_full_run_is_stored_with_alerts(settings):
    now = pd.Timestamp.now().floor("h")
    hist = pd.DataFrame({"station_id": ["s1", "s1", "s2", "s2"],
                         "time": [now - pd.Timedelta(hours=1), now, now, now - pd.Timedelta(hours=2)],
                         "pm25": [80.0, 90.0, 25.0, 0.04], "pm10": [120.0, None, 40.0, 2000.0]})  # 0.04 rounds to 0: skipped
    run_id = db.record(settings, STATIONS, hist, _forecast(now), "ok")
    assert run_id == 1
    with db.connect(settings) as conn:
        assert conn.execute("SELECT COUNT(*) FROM stations").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM readings").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM forecasts WHERE run_id = 1").fetchone()[0] == 6
        # Only Peenya's three hours reach the 30% alert level.
        assert conn.execute("SELECT COUNT(*) FROM alerts WHERE station_id = 's1'").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM alerts WHERE station_id = 's2'").fetchone()[0] == 0
    run = db.recent_runs(settings)[0]
    assert run["status"] == "ok" and run["stations_reporting"] == 2
    week = {r["station_id"]: r for r in db.station_week(settings)}
    assert week["s1"]["avg_pm25"] == 85.0 and week["s1"]["alert_hours"] == 3


def test_zero_stations_run_and_upserts(settings):
    db.record(settings, STATIONS, None, None, "zero_stations", "Zero stations reporting")
    run = db.recent_runs(settings)[0]
    assert run["status"] == "zero_stations" and run["stations_reporting"] == 0
    # A corrected reading replaces the old one instead of duplicating it.
    t = pd.Timestamp("2026-12-01 10:00")
    db.record(settings, STATIONS, pd.DataFrame({"station_id": ["s1"], "time": [t], "pm25": [50.0]}), None, "failed")
    db.record(settings, STATIONS, pd.DataFrame({"station_id": ["s1"], "time": [t], "pm25": [55.0]}), None, "failed")
    with db.connect(settings) as conn:
        assert [tuple(r) for r in conn.execute("SELECT pm25 FROM readings")] == [(55.0,)]


def test_constraints_reject_bad_rows(settings):
    db.init_db(settings)
    with db.connect(settings) as conn:
        with pytest.raises(sqlite3.IntegrityError):  # unknown station: foreign key
            conn.execute("INSERT INTO readings (station_id, time, pm25) VALUES ('nope', '2026-12-01 10:00', 40)")
        db.save_stations(conn, STATIONS)
        with pytest.raises(sqlite3.IntegrityError):  # impossible value: CHECK
            conn.execute("INSERT INTO readings (station_id, time, pm25) VALUES ('s1', '2026-12-01 10:00', 2000)")
        with pytest.raises(sqlite3.IntegrityError):  # unknown run status: CHECK
            conn.execute("INSERT INTO forecast_runs (started_at, status) VALUES ('2026-12-01', 'maybe')")
