"""Tests unitarios de Fase 4 (research/purged_cv.py y research/v2_signals.py)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from research.backtest import roundtrip_pnl  # noqa: E402
from research.purged_cv import (  # noqa: E402
    CausalZScoreScaler,
    L2LogisticClassifier,
    PurgedEmbargoSplit,
    purge_train_indices,
    sample_uniqueness_weights,
)
from research.v2_signals import (  # noqa: E402
    build_h3_meta_features,
    calmar,
    h3_trend_decision,
    h3_volfilter_decision,
    max_drawdown,
    overnight_pnl_from_decision,
    overnight_vol_target_decision,
    permute_weekly_activity,
    session_prices_v2,
    walk_forward_meta_h3,
)


# ── PurgedEmbargoSplit & purge_train_indices ────────────────────────────
def test_purged_kfold_eliminates_horizon_overlap_and_embargoes_post_test():
    ts = pd.date_range("2022-01-01", periods=60, freq="D")
    # Cada muestra dura 4 días: [t, t + 4d]
    te = ts + pd.Timedelta(days=4)

    cv = PurgedEmbargoSplit(n_splits=3, embargo_bars=5, expanding=False)
    folds = list(cv.split(ts, te))
    assert len(folds) == 3

    for train_idx, test_idx in folds:
        test_start = ts[test_idx].min()
        test_end = te[test_idx].max()
        test_max_pos = int(test_idx.max())

        # Ninguna muestra de train puede solapar [test_start, test_end]
        for i in train_idx:
            assert te[i] < test_start or ts[i] > test_end
            # Y ninguna puede caer dentro del embargo posterior al test
            assert not (test_max_pos < i <= test_max_pos + 5)


def test_purged_expanding_enforces_strict_causality_and_pre_embargo():
    ts = pd.date_range("2022-01-01", periods=80, freq="D")
    te = ts + pd.Timedelta(days=3)

    cv = PurgedEmbargoSplit(n_splits=3, embargo_bars=4, expanding=True)
    folds = list(cv.split(ts, te))
    assert len(folds) == 3

    for train_idx, test_idx in folds:
        test_min_pos = int(test_idx.min())
        test_start = ts[test_idx].min()
        assert np.all(train_idx < test_min_pos - 4 + 1)
        assert np.all(train_idx < test_min_pos - 3)
        assert (te[train_idx] < test_start).all()


def test_purge_train_indices_rejects_inverted_intervals():
    ts = pd.date_range("2022-01-01", periods=10, freq="D")
    te = ts - pd.Timedelta(days=1)
    with pytest.raises(ValueError):
        purge_train_indices(ts, te, np.arange(5), np.arange(5, 10))


# ── sample_uniqueness_weights ───────────────────────────────────────────
def test_uniqueness_weights_disjoint_and_relay_intervals_are_uniform():
    # Operaciones consecutivas [t, t+1] y [t+1, t+2] no son concurrentes
    ts = pd.date_range("2024-01-01", periods=6, freq="D")
    te = ts + pd.Timedelta(days=1)
    w = sample_uniqueness_weights(ts, te)
    assert np.allclose(w, np.ones(6))


def test_uniqueness_weights_downweights_clustered_overlapping_samples():
    # 4 muestras idénticas solapadas en [día 0, día 4] y 1 muestra aislada en [día 10, día 14]
    ts = pd.to_datetime(["2024-01-01"] * 4 + ["2024-01-11"])
    te = pd.to_datetime(["2024-01-05"] * 4 + ["2024-01-15"])
    w = sample_uniqueness_weights(ts, te)
    assert pytest.approx(w.mean(), rel=1e-9) == 1.0
    # u_solapadas = 0.25, u_aislada = 1.0 -> la aislada pesa 4x más que cada solapada
    assert np.allclose(w[:4] * 4.0, w[4])


# ── CausalZScoreScaler & L2LogisticClassifier ───────────────────────────
def test_causal_zscore_scaler_uses_only_train_stats_and_handles_nan():
    X_tr = np.array([[1.0, 10.0], [2.0, 10.0], [3.0, 10.0], [np.nan, 10.0]])
    X_te = np.array([[100.0, 25.0], [np.nan, np.inf]])
    sc = CausalZScoreScaler(clip=4.0).fit(X_tr)
    assert sc.mean_[0] == pytest.approx(2.0)
    assert sc.std_[1] == pytest.approx(1.0)  # columna constante -> std segura 1.0
    Z_te = sc.transform(X_te)
    assert np.isfinite(Z_te).all()
    assert Z_te[0, 0] == pytest.approx(4.0)  # recortado al clip
    assert Z_te[1, 0] == pytest.approx(0.0)  # NaN -> 0 tras estandarizar


def test_l2_logistic_recovers_signal_and_shrinks_with_higher_lambda():
    rng = np.random.default_rng(123)
    X = rng.normal(0, 1, (300, 3))
    logits = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.3
    y = (rng.uniform(0, 1, 300) < 1.0 / (1.0 + np.exp(-logits))).astype(float)

    clf_weak = L2LogisticClassifier(reg_lambda=0.5).fit(X, y)
    clf_strong = L2LogisticClassifier(reg_lambda=50.0).fit(X, y)

    assert clf_weak.coef_[0] > 0 and clf_weak.coef_[1] < 0
    assert np.linalg.norm(clf_strong.coef_) < np.linalg.norm(clf_weak.coef_)
    probs = clf_weak.predict_proba(np.array([[3.0, -3.0, 0.0], [-3.0, 3.0, 0.0]]))
    assert probs[0] > 0.85 and probs[1] < 0.15


# ── session_prices_v2 & causalidad estricta ─────────────────────────────
def _synthetic_session_day(et_day: str, utc_offset_h: int) -> pd.DataFrame:
    et_idx = pd.date_range(f"{et_day} 09:30", f"{et_day} 16:10", freq="1min")
    utc = (et_idx + pd.Timedelta(hours=utc_offset_h)).tz_localize("UTC")
    hm = et_idx.hour * 60 + et_idx.minute
    p = hm.astype(float).values
    vol = np.where((hm >= 930) & (hm <= 959), 10, 2)
    return pd.DataFrame(
        {
            "ts_event": utc.strftime("%Y-%m-%d %H:%M:%S+00:00"),
            "open": p,
            "high": p + 2.0,
            "low": p - 3.0,
            "close": p + 0.5,
            "open_raw": p,
            "high_raw": p + 2.0,
            "low_raw": p - 3.0,
            "close_raw": p + 0.5,
            "volume": vol,
        }
    )


def test_session_prices_v2_computes_rth_range_and_last30_volume():
    sp = session_prices_v2(_synthetic_session_day("2024-03-20", 4)).iloc[0]
    assert sp.open_0930 == 570.0
    assert sp.close_1600 == 959.5
    assert sp.rth_high == 959.0 + 2.0
    assert sp.rth_low == 570.0 - 3.0
    # RTH tiene 390 minutos (09:30..15:59): 360 min * 2 + 30 min * 10 = 1020
    assert sp.rth_vol == 360 * 2 + 30 * 10
    assert sp.last30_vol == 30 * 10


def _synthetic_daily_sessions(n_days: int = 900, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2017-01-02", periods=n_days)
    r_on = rng.normal(0.0004, 0.006, n_days)
    r_day = rng.normal(0.0001, 0.010, n_days)

    close_1600 = np.empty(n_days)
    open_0930 = np.empty(n_days)
    close_1600[0] = 10_000.0
    open_0930[0] = 9_980.0
    for i in range(1, n_days):
        open_0930[i] = close_1600[i - 1] * (1.0 + r_on[i])
        close_1600[i] = open_0930[i] * (1.0 + r_day[i])

    close_1530 = open_0930 * 0.2 + close_1600 * 0.8
    hi = np.maximum(open_0930, close_1600) * 1.004
    lo = np.minimum(open_0930, close_1600) * 0.996
    rth_vol = rng.integers(80_000, 150_000, n_days).astype(float)
    last30_vol = rth_vol * rng.uniform(0.12, 0.28, n_days)

    return pd.DataFrame(
        {
            "open_0930": open_0930,
            "open_0930_raw": open_0930,
            "close_1000": (open_0930 + close_1600) * 0.5,
            "close_1000_raw": (open_0930 + close_1600) * 0.5,
            "close_1530": close_1530,
            "close_1530_raw": close_1530,
            "close_1600": close_1600,
            "close_1600_raw": close_1600,
            "exec_1605": close_1600,
            "exec_1605_raw": close_1600,
            "daily_close": close_1600,
            "daily_close_raw": close_1600,
            "rth_high": hi,
            "rth_low": lo,
            "rth_vol": rth_vol,
            "last30_vol": last30_vol,
        },
        index=idx,
    )


def test_v2_features_filters_and_vol_target_are_strictly_causal_at_1600():
    sp = _synthetic_daily_sessions(400)
    cut = 320  # Día t = sp.index[320]

    f_base = build_h3_meta_features(sp)
    tr_base = h3_trend_decision(sp.daily_close, 200)
    vf_base = h3_volfilter_decision(sp.daily_close.pct_change(), 21, 0.80, 252)
    vt_base = overnight_vol_target_decision(sp, point_value=2.0, target_usd=1000.0)

    # Perturbar masivamente todo a partir de t+1 (incluido open_0930[t+1])
    shocked = sp.copy()
    for col in shocked.columns:
        shocked.iloc[cut + 1 :, shocked.columns.get_loc(col)] *= 50.0

    f_sh = build_h3_meta_features(shocked)
    tr_sh = h3_trend_decision(shocked.daily_close, 200)
    vf_sh = h3_volfilter_decision(shocked.daily_close.pct_change(), 21, 0.80, 252)
    vt_sh = overnight_vol_target_decision(shocked, point_value=2.0, target_usd=1000.0)

    pd.testing.assert_frame_equal(f_base.iloc[: cut + 1], f_sh.iloc[: cut + 1])
    pd.testing.assert_series_equal(tr_base.iloc[: cut + 1], tr_sh.iloc[: cut + 1])
    pd.testing.assert_series_equal(vf_base.iloc[: cut + 1], vf_sh.iloc[: cut + 1])
    pd.testing.assert_series_equal(vt_base.iloc[: cut + 1], vt_sh.iloc[: cut + 1])


def test_overnight_pnl_from_decision_matches_h3_and_applies_t_decision_to_t_plus_1():
    sp = _synthetic_daily_sessions(30)
    ones = pd.Series(1.0, index=sp.index)
    pnl_ones = overnight_pnl_from_decision(sp, ones, point_value=2.0, cost_pts=1.25, index=sp.index)

    on_ret = sp.open_0930 / sp.close_1600.shift(1) - 1.0
    prev_raw = sp.close_1600_raw.shift(1)
    ok = on_ret.notna() & prev_raw.notna()
    ref_h3 = roundtrip_pnl(ones[ok], on_ret[ok], prev_raw[ok], 2.0, 1.25).reindex(sp.index).fillna(0.0)
    pd.testing.assert_series_equal(pnl_ones, ref_h3)

    # Si a las 16:00 del día 10 decidimos 0 contratos, el PnL contabilizado en el día 11 debe ser 0.0
    dec = ones.copy()
    dec.iloc[10] = 0.0
    pnl_dec = overnight_pnl_from_decision(sp, dec, point_value=2.0, cost_pts=1.25, index=sp.index)
    assert pnl_dec.iloc[11] == 0.0
    assert pnl_dec.iloc[10] == ref_h3.iloc[10]


def test_walk_forward_meta_h3_is_causal_across_year_boundaries():
    sp = _synthetic_daily_sessions(900)  # ~2017..2020
    dec_base = walk_forward_meta_h3(sp, point_value=2.0, cost_pts=1.25, model_kind="l2", first_test_year=2019)

    shocked = sp.copy()
    mask_2020 = shocked.index.year >= 2020
    shocked.loc[mask_2020, ["open_0930", "close_1600", "daily_close"]] *= 10.0
    dec_sh = walk_forward_meta_h3(shocked, point_value=2.0, cost_pts=1.25, model_kind="l2", first_test_year=2019)

    # Todas las decisiones de 2019 (incluido el último día hábil de 2019) son invariantes a 2020
    idx_2019 = sp.index[sp.index.year == 2019]
    pd.testing.assert_series_equal(dec_base.loc[idx_2019], dec_sh.loc[idx_2019])


def test_permute_weekly_activity_and_drawdown_metrics():
    idx = pd.bdate_range("2024-01-01", periods=100)
    dec = pd.Series((np.arange(100) % 3 == 0).astype(float), index=idx)
    perm = permute_weekly_activity(dec, np.random.default_rng(7))
    assert perm.sum() == dec.sum()
    assert not perm.equals(dec)

    pnl = pd.Series([100.0, 50.0, -80.0, -40.0, 200.0], index=idx[:5])
    assert max_drawdown(pnl) == pytest.approx(120.0)
    assert calmar(pnl) == pytest.approx((pnl.mean() * 252) / 120.0)
