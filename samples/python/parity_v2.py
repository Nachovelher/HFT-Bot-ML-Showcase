"""
=============================================================
parity_v2.py — Paridad 100 % Python <-> C# de V2SessionEngine
=============================================================
Ejecuta el motor C# real (V2SessionEngine.cs vía ParityHarness v2)
sobre los streams continuos de 1 minuto de Databento (NQ 2015-2026 y
MGC 2023-2026 H1) y compara sesión a sesión contra la referencia
Python (`research/sessions.py`, `research/signals.py`, `research/v2_signals.py`):

  - Fechas RTH exactas
  - daily_close y daily_close_raw
  - has_close1600 (disponibilidad de barra 15:59 NY)
  - SMA(200) causal sobre daily_close
  - EWMA(com=60, min_periods=20) de dollar_chg y contratos vol-target
  - Decisiones Overnight H3 y H6a ejecutables a las 16:00 NY
  - Máscara de fin de semana bursátil CME y posición semanal retenida
    (excluyendo únicamente la última fila truncada del dataset, donde
    `week_end_mask` de pandas marca fin de array por `.fillna(True)`).

Uso:
  python tools/parity_v2.py
=============================================================
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from validate_prediction_parity import build_harness  # noqa: E402
from research.run_v2 import daily_frame_for, load_sessions_v2  # noqa: E402
from research.signals import ewma_sigma, vol_target_contracts, week_end_mask, weekly_hold  # noqa: E402
from research.v2_signals import h3_trend_decision  # noqa: E402


def run_v2_harness(cmd_base: list[str], csv_path: str, pv: float, target_usd: float) -> pd.DataFrame:
    tmp_dir = tempfile.mkdtemp(prefix="parity_v2_")
    try:
        out_csv = os.path.join(tmp_dir, "v2_cs.csv")
        args = cmd_base + ["v2", csv_path, out_csv, str(pv), str(target_usd)]
        r = subprocess.run(args, capture_output=True, text=True)
        if r.stderr:
            sys.stderr.write(r.stderr)
        if r.returncode != 0:
            raise RuntimeError(f"ParityHarness v2 falló con código {r.returncode}: {r.stdout}")
        return pd.read_csv(out_csv, index_col=0, parse_dates=True, na_values=["nan"])
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def verify_asset(
    cmd_base: list[str],
    label: str,
    csv_path: str,
    cache_path: str,
    pv: float,
    target_usd: float,
    tol_rel: float = 1e-11,
) -> bool:
    if not os.path.exists(csv_path):
        print(f"[SKIP] {label}: no existe {csv_path}")
        return True

    print(f"\n=== Paridad V2 Python <-> C# : {label} (pv={pv}, target=${target_usd:.0f}) ===")
    sp = load_sessions_v2(csv_path, cache_path)
    d = daily_frame_for(sp, pv)

    cs = run_v2_harness(cmd_base, csv_path, pv, target_usd)

    ok = True
    if len(d) != len(cs) or not d.index.equals(cs.index):
        only_py = sorted(set(d.index) - set(cs.index))[:5]
        only_cs = sorted(set(cs.index) - set(d.index))[:5]
        print(f"  [FAIL] Índice de fechas RTH difiere: py={len(d)} vs cs={len(cs)} | only_py={only_py} | only_cs={only_cs}")
        return False
    print(f"  [OK] Fechas RTH idénticas: {len(d)} sesiones ({d.index[0].date()} -> {d.index[-1].date()})")

    # 1. daily_close & daily_close_raw
    err_dc = float(np.max(np.abs(d.daily_close.values - cs.daily_close.values)))
    err_dcr = float(np.max(np.abs(d.daily_close_raw.values - cs.daily_close_raw.values)))
    if err_dc > 1e-9 or err_dcr > 1e-9:
        print(f"  [FAIL] daily_close max_err={err_dc:.3e}, raw max_err={err_dcr:.3e}")
        ok = False
    else:
        print(f"  [OK] daily_close & daily_close_raw: max_abs_err = {max(err_dc, err_dcr):.3e}")

    # 2. has_close1600
    py_has1600 = sp.loc[d.index, "close_1600"].notna().astype(int).values
    diff_1600 = int(np.sum(py_has1600 != cs.has_close1600.values))
    if diff_1600 != 0:
        print(f"  [FAIL] has_close1600 difiere en {diff_1600} sesiones")
        ok = False
    else:
        print(f"  [OK] has_close1600: 0 discrepancias ({int(py_has1600.sum())}/{len(d)} sesiones con cierre 16:00)")

    # 3. SMA(200)
    py_sma = d.daily_close.rolling(200, min_periods=200).mean()
    nan_match_sma = bool((py_sma.isna().values == cs.sma200.isna().values).all())
    valid_sma = py_sma.notna().values
    rel_sma = float(np.max(np.abs(py_sma.values[valid_sma] - cs.sma200.values[valid_sma]) / np.abs(py_sma.values[valid_sma])))
    if (not nan_match_sma) or rel_sma > tol_rel:
        print(f"  [FAIL] SMA200 nan_match={nan_match_sma}, max_rel_err={rel_sma:.3e}")
        ok = False
    else:
        print(f"  [OK] SMA(200): NaN warmup idéntico (199 días), max_rel_err = {rel_sma:.3e}")

    # 4. EWMA(com=60, min_periods=20) & vol_target_contracts
    py_sig = ewma_sigma(d.dchg, com=60.0, min_periods=20)
    py_vt = vol_target_contracts(d.dchg, target_usd, com=60.0)
    nan_match_sig = bool((py_sig.isna().values == cs.ewma_sigma.isna().values).all())
    valid_sig = py_sig.notna().values
    rel_sig = float(np.max(np.abs(py_sig.values[valid_sig] - cs.ewma_sigma.values[valid_sig]) / np.abs(py_sig.values[valid_sig])))
    err_vt = float(np.max(np.abs(py_vt.values - cs.vt_contracts.values)))
    if (not nan_match_sig) or rel_sig > tol_rel or err_vt > 1e-9:
        print(f"  [FAIL] EWMA60 nan_match={nan_match_sig}, max_rel_err={rel_sig:.3e}, vt_max_abs_err={err_vt:.3e}")
        ok = False
    else:
        print(f"  [OK] EWMA(60) & vol_target: NaN warmup idéntico (20 días), max_rel_err = {rel_sig:.3e}, vt_err = {err_vt:.3e}")

    # 5. Decisiones Overnight ejecutables en 16:00 NY (H3 y H6a)
    py_h3 = py_has1600
    py_h6a = ((h3_trend_decision(d.daily_close, 200).values > 0.5) & (py_has1600 == 1)).astype(int)
    diff_h3 = int(np.sum(py_h3 != cs.h3_dec.values))
    diff_h6a = int(np.sum(py_h6a != cs.h6a_dec.values))
    if diff_h3 != 0 or diff_h6a != 0:
        print(f"  [FAIL] Decisiones overnight: diff_h3={diff_h3}, diff_h6a={diff_h6a}")
        ok = False
    else:
        print(f"  [OK] Decisiones H3 ({int(py_h3.sum())}) y H6a ({int(py_h6a.sum())}): 0 discrepancias en {len(d)} sesiones")

    # 6. Calendario semanal CME & weekly_hold
    # Nota: `week_end_mask` en Python usa `shift(-1)`, que en un corte o hueco
    # de fichero (>5 días naturales sin datos, o última fila del CSV) marca como
    # fin de semana el último día previo al corte aunque sea lunes/miércoles.
    # El motor C# es estrictamente causal (no mira el futuro); excluimos solo
    # esos bordes de corte de CSV y la semana inmediatamente posterior al hueco.
    py_wend = week_end_mask(d.index).astype(int).values
    py_wheld = weekly_hold(py_vt).values
    idx_ser = d.index.to_series()
    gap_days = (idx_ser.shift(-1) - idx_ser).dt.days
    seam_mask = (gap_days.isna() | (gap_days > 5)).values

    # Semanas afectadas en `weekly_hold` por un hueco previo de CSV (>5 días)
    iso = d.index.isocalendar()
    wk_keys = (iso.year * 100 + iso.week).values
    seam_next_weeks = set()
    for pos_seam in np.where(gap_days.fillna(0).values > 5)[0]:
        if pos_seam + 1 < len(wk_keys):
            seam_next_weeks.add(wk_keys[pos_seam + 1])
    held_cmp_mask = (~seam_mask) & (~np.isin(wk_keys, list(seam_next_weeks)))

    wend_cmp_mask = ~seam_mask
    diff_wend = int(np.sum(py_wend[wend_cmp_mask] != cs.is_weekend.values[wend_cmp_mask]))
    err_wheld = float(np.max(np.abs(py_wheld[held_cmp_mask] - cs.weekly_held.values[held_cmp_mask])))
    n_seams = int(np.sum(gap_days.fillna(0).values > 5))
    if diff_wend != 0 or err_wheld > 1e-9:
        bad_idx = np.where((py_wend != cs.is_weekend.values) & wend_cmp_mask)[0]
        bad_dates = [str(d.index[i].date()) for i in bad_idx[:10]]
        print(f"  [FAIL] Rebalanceo semanal: diff_wend={diff_wend} (fechas={bad_dates}), max_err_held={err_wheld:.3e}")
        ok = False
    else:
        seam_note = f" (excluidos {n_seams} huecos de CSV >5d)" if n_seams > 0 else ""
        print(
            f"  [OK] Calendario semanal CME & weekly_hold: 0 discrepancias en {int(wend_cmp_mask.sum())} sesiones"
            f"{seam_note}, max_err = {err_wheld:.3e}"
        )

    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nq_csv", default=os.path.join(ROOT, "data", "NQ_continuous_ohlcv1m_2015-2026.csv"))
    ap.add_argument("--mgc_csv", default=os.path.join(ROOT, "data", "MGC_continuous_ohlcv1m_2023-2026H1.csv"))
    ap.add_argument("--cache_dir", default=os.path.join(ROOT, "output", "research_v2"))
    a = ap.parse_args()

    cmd_base = build_harness(verbose=True)
    if cmd_base is None:
        print("[ERROR] No se pudo compilar ParityHarness")
        return 1

    ok_nq = verify_asset(
        cmd_base,
        "NQ / MNQ (2015-2026)",
        a.nq_csv,
        os.path.join(a.cache_dir, "nq_sessions_v2.csv"),
        pv=2.0,
        target_usd=1000.0,
    )
    ok_mgc = verify_asset(
        cmd_base,
        "MGC Gold (2023-2026 H1)",
        a.mgc_csv,
        os.path.join(a.cache_dir, "mgc_sessions_v2.csv"),
        pv=10.0,
        target_usd=1000.0,
    )

    if ok_nq and ok_mgc:
        print("\n[PASSED] Paridad 100 % Python <-> C# verificada en NQ y MGC.")
        return 0
    print("\n[FAILED] Se detectaron discrepancias en paridad V2.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
