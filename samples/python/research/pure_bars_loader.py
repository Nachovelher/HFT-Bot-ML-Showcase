"""
Cargador y validador para las barras exportadas por `PureBarsExporter`
(PureDeltaImbalance 910, PureDollar 911, PureReversal 912, PureAdaptiveRange 913).

Garantías (fail-closed):
- Verifica presencia de todas las columnas requeridas del esquema v1.0.
- Parsea timestamps en UTC y comprueba orden cronológico no decreciente.
- Valida invariantes OHLC (high >= max(open, close), low <= min(open, close), finitos).
- Comprueba que la tasa de desajuste de volumen (`vol_diff != 0`) no supera
  `max_mismatch_rate` (default 1 %) cuando `include_tick_metrics=true`.
- Expone `next_open_execution(df)` para simular entradas causales al open de la
  barra siguiente anulando cruces de sesión (`is_session_start.shift(-1) == 1`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = (
    "bar_idx",
    "open_time_utc",
    "close_time_utc",
    "duration_ms",
    "is_session_start",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "tick_count",
    "buy_vol",
    "sell_vol",
    "delta",
    "delta_pct",
    "max_delta",
    "min_delta",
    "notional_usd",
    "vwap_bar",
    "poc_price",
    "close_bid",
    "close_ask",
    "vol_diff",
)


def load_pure_bars(
    csv_path: str | Path,
    max_mismatch_rate: float = 0.01,
    require_meta: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Carga el CSV de `PureBarsExporter` y su sidecar `.meta.json` (si existe)."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el CSV de PureBars: {path}")

    meta_path = path.with_suffix(".meta.json")
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    elif require_meta:
        raise FileNotFoundError(f"Falta sidecar .meta.json requerido: {meta_path}")

    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas esperadas en {path.name}: {missing}")

    if df.empty:
        raise ValueError(f"El CSV {path.name} no contiene barras")

    df["close_time_utc"] = pd.to_datetime(df["close_time_utc"], utc=True)
    if df["close_time_utc"].isna().any():
        raise ValueError("close_time_utc contiene valores nulos o inválidos")
    if not df["close_time_utc"].is_monotonic_increasing:
        raise ValueError("close_time_utc no está ordenado cronológicamente")

    if df["open_time_utc"].notna().any():
        df["open_time_utc"] = pd.to_datetime(df["open_time_utc"], utc=True)

    # Invariantes OHLC estrictos (las 4 Pure*BarsType garantizan OHLC 100 % real)
    ohlc = df[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not np.isfinite(ohlc).all():
        raise ValueError("OHLC contiene NaN o infinitos")
    hi_ok = df["high"] >= np.maximum(df["open"], df["close"]) - 1e-9
    lo_ok = df["low"] <= np.minimum(df["open"], df["close"]) + 1e-9
    span_ok = df["high"] >= df["low"] - 1e-9
    if not (hi_ok & lo_ok & span_ok).all():
        bad = int((~(hi_ok & lo_ok & span_ok)).sum())
        raise ValueError(f"Invariante OHLC violado en {bad} barra(s) de {path.name}")

    df["is_session_start"] = df["is_session_start"].astype(int)

    include_ticks = bool(meta.get("include_tick_metrics", (df["tick_count"] > 0).any()))
    if include_ticks and max_mismatch_rate >= 0.0:
        mismatch_rate = float((df["vol_diff"].fillna(0) != 0).mean())
        if mismatch_rate > max_mismatch_rate:
            raise ValueError(
                f"Desajuste de sincronización tick->barra excesivo en {path.name}: "
                f"{mismatch_rate:.2%} > {max_mismatch_rate:.2%} (vol_diff != 0)"
            )

    return df, meta


def next_open_execution(df: pd.DataFrame, allow_cross_session: bool = False) -> pd.Series:
    """Devuelve el precio de entrada causal al open de la barra siguiente (`open.shift(-1)`).

    Por defecto enmascara con `NaN` cuando la barra siguiente abre una nueva sesión
    (`is_session_start.shift(-1) == 1`) para evitar simular fills cruzando cierres diarios
    o rollovers sin notarlo.
    """
    nxt = df["open"].shift(-1).astype(float)
    if not allow_cross_session and "is_session_start" in df.columns:
        crosses = df["is_session_start"].shift(-1).fillna(1).astype(int) == 1
        nxt = nxt.mask(crosses)
    return nxt


def spread_in_ticks(df: pd.DataFrame, tick_size: float) -> pd.Series:
    """Horquilla al cierre en ticks (`(close_ask - close_bid) / tick_size`), NaN si falta quote."""
    if tick_size <= 0:
        raise ValueError("tick_size debe ser > 0")
    spr = (df["close_ask"] - df["close_bid"]) / tick_size
    return spr.where(spr >= 0.0)
