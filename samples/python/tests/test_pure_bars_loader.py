import json

import numpy as np
import pandas as pd
import pytest

from research.pure_bars_loader import (
    REQUIRED_COLUMNS,
    load_pure_bars,
    next_open_execution,
    spread_in_ticks,
)


def _write_sample_export(tmp_path, rows, meta=None):
    csv_path = tmp_path / "MNQ_PureDelta_250_20261012_20261012.csv"
    df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
    df.to_csv(csv_path, index=False)
    if meta is not None:
        meta_path = csv_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return csv_path


def _sample_rows():
    return [
        [
            0, "2026-10-12 13:30:00.100", "2026-10-12 13:30:01.250", 1150, 1,
            21000.25, 21001.00, 21000.00, 21000.75, 250,
            40, 250, 0, 250, 1.0, 250, 0,
            10500300.0, 21000.60, 21000.50, 21000.50, 21000.75, 0,
        ],
        [
            1, "2026-10-12 13:30:01.250", "2026-10-12 13:30:02.900", 1650, 0,
            21000.75, 21001.25, 21000.25, 21000.50, 300,
            52, 100, 200, -100, -0.333333, 20, -120,
            12600400.0, 21000.67, 21000.75, 21000.25, 21000.75, 0,
        ],
        [
            2, "2026-10-12 22:00:00.010", "2026-10-12 22:00:05.000", 4990, 1,
            21005.00, 21006.00, 21004.50, 21005.50, 260,
            35, 255, 5, 250, 0.961538, 250, -5,
            10922800.0, 21005.38, 21005.25, 21005.25, 21005.50, 0,
        ],
    ]


def test_load_pure_bars_valid_csv_and_meta(tmp_path):
    meta = {
        "exporter_version": "1.0",
        "master_instrument": "MNQ",
        "bars_period_type_id": 910,
        "bars_type_tag": "PureDelta",
        "tick_size": 0.25,
        "point_value": 2.0,
        "include_tick_metrics": True,
        "bars_exported": 3,
        "vol_mismatch_bars": 0,
    }
    csv_path = _write_sample_export(tmp_path, _sample_rows(), meta=meta)
    df, loaded_meta = load_pure_bars(csv_path, require_meta=True)

    assert len(df) == 3
    assert loaded_meta["bars_type_tag"] == "PureDelta"
    assert str(df["close_time_utc"].dt.tz) == "UTC"

    spr = spread_in_ticks(df, tick_size=0.25)
    assert np.allclose(spr.to_numpy(), [1.0, 2.0, 1.0])


def test_next_open_execution_blocks_session_crossing(tmp_path):
    csv_path = _write_sample_export(tmp_path, _sample_rows())
    df, _ = load_pure_bars(csv_path)

    nxt = next_open_execution(df, allow_cross_session=False)
    # Barra 0 -> entra al open de barra 1 (misma sesión)
    assert nxt.iloc[0] == pytest.approx(21000.75)
    # Barra 1 -> barra 2 es nueva sesión (is_session_start=1) -> NaN
    assert np.isnan(nxt.iloc[1])
    # Última barra -> sin siguiente -> NaN
    assert np.isnan(nxt.iloc[2])

    nxt_cross = next_open_execution(df, allow_cross_session=True)
    assert nxt_cross.iloc[1] == pytest.approx(21005.00)


def test_load_pure_bars_aborts_on_excessive_vol_mismatch(tmp_path):
    rows = _sample_rows()
    rows[0][-1] = 15  # vol_diff != 0 -> 1/3 = 33.3% > 1%
    csv_path = _write_sample_export(tmp_path, rows)

    with pytest.raises(ValueError, match="Desajuste de sincronización"):
        load_pure_bars(csv_path, max_mismatch_rate=0.01)


def test_load_pure_bars_aborts_on_invalid_ohlc(tmp_path):
    rows = _sample_rows()
    rows[1][6] = 20999.0  # high < open/close
    csv_path = _write_sample_export(tmp_path, rows)

    with pytest.raises(ValueError, match="Invariante OHLC"):
        load_pure_bars(csv_path)
