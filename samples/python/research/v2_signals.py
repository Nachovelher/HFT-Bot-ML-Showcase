"""
Señales, features causales de sesión, dimensionamiento y walk-forward con Purged CV
para las hipótesis pre-registradas en docs/HIPOTESIS_V2.md.

Convención temporal estricta:
- Todas las decisiones y features de la fila `t` se evalúan a las 16:00 NY de `t`,
  usando únicamente barras con cierre <= 16:00 NY de `t`.
- La operación overnight decidida a las 16:00 NY de `t` entra a `close_1600[t]` y
  sale a `open_0930[t+1]`; su PnL se contabiliza en la fecha `t+1` (misma convención
  que `H3` y `positions_pnl` en `research/run_nq.py`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.backtest import roundtrip_pnl
from research.evaluate import sharpe
from research.purged_cv import (
    CausalZScoreScaler,
    L2LogisticClassifier,
    PurgedEmbargoSplit,
    purge_train_indices,
    sample_uniqueness_weights,
)
from research.sessions import M_0930, M_0959, M_1529, M_1559, M_1605, M_1700, NY
from research.signals import ewma_sigma

H3_META_FEATURES = [
    "r_intra",
    "r_last30",
    "ibs",
    "vol_ratio",
    "dist_sma200",
    "r_5d",
    "on_mean5_z",
    "last30_vol_share",
]


def _first(frame: pd.DataFrame, col: str) -> pd.Series:
    return frame.groupby("date")[col].first()


def _last(frame: pd.DataFrame, col: str) -> pd.Series:
    return frame.groupby("date")[col].last()


def session_prices_v2(cont: pd.DataFrame) -> pd.DataFrame:
    """Extiende `session_prices` con rango y volumen RTH (09:30..15:59 NY)
    y volumen de la última media hora (15:30..15:59 NY), conocidos a las 16:00 NY."""
    ts = pd.to_datetime(cont.ts_event, utc=True).dt.tz_convert(NY)
    cols = {
        "date": ts.dt.tz_localize(None).dt.normalize().values,
        "hm": (ts.dt.hour * 60 + ts.dt.minute).values,
        "open": cont.open.values,
        "close": cont.close.values,
        "open_raw": cont.open_raw.values,
        "close_raw": cont.close_raw.values,
        "high": cont["high"].values if "high" in cont.columns else cont.close.values,
        "low": cont["low"].values if "low" in cont.columns else cont.close.values,
        "volume": cont["volume"].values if "volume" in cont.columns else np.ones(len(cont)),
    }
    base = pd.DataFrame(cols)
    out = {}
    for name, minute, col in (
        ("open_0930", M_0930, "open"),
        ("close_1000", M_0959, "close"),
        ("close_1530", M_1529, "close"),
        ("close_1600", M_1559, "close"),
    ):
        at = base[base.hm == minute]
        out[name] = _last(at, col)
        out[name + "_raw"] = _last(at, col + "_raw")

    after = base[(base.hm >= M_1605) & (base.hm < M_1700)]
    out["exec_1605"] = _first(after, "close")
    out["exec_1605_raw"] = _first(after, "close_raw")

    rth = base[(base.hm >= M_0930) & (base.hm <= M_1559)]
    out["daily_close"] = _last(rth, "close")
    out["daily_close_raw"] = _last(rth, "close_raw")
    out["rth_high"] = rth.groupby("date")["high"].max()
    out["rth_low"] = rth.groupby("date")["low"].min()
    out["rth_vol"] = rth.groupby("date")["volume"].sum()

    last30 = base[(base.hm >= M_1529 + 1) & (base.hm <= M_1559)]  # 15:30..15:59
    out["last30_vol"] = last30.groupby("date")["volume"].sum()

    df = pd.DataFrame(out).sort_index()
    df["last30_vol"] = df["last30_vol"].fillna(0.0)
    return df


def h3_trend_decision(daily_close: pd.Series, window: int = 200) -> pd.Series:
    """Decisión en 16:00 de t: 1.0 si daily_close[t] > SMA(window)[t], 0.0 si no."""
    sma = daily_close.rolling(window, min_periods=window).mean()
    return (daily_close > sma).astype(float).where(sma.notna(), 0.0)


def h3_volfilter_decision(
    r_close: pd.Series,
    vol_window: int = 21,
    quantile: float = 0.80,
    min_history: int = 252,
) -> pd.Series:
    """Decisión en 16:00 de t: 1.0 si std21(r_close)[t] < p80 expansivo causal."""
    rv = r_close.rolling(vol_window, min_periods=vol_window).std(ddof=1)
    q_exp = rv.expanding(min_periods=min_history).quantile(quantile)
    return (rv < q_exp).astype(float).where(q_exp.notna(), 0.0)


def overnight_vol_target_decision(
    sp: pd.DataFrame,
    point_value: float,
    target_usd: float,
    com: float = 60.0,
    min_periods: int = 20,
    cap_mult: float = 3.0,
) -> pd.Series:
    """Tamaño overnight decidido a las 16:00 de `t` usando solo cambios nocturnos
    ya cerrados hasta las 09:30 de `t` (causal)."""
    prev_c = sp.close_1600.shift(1)
    prev_c_raw = sp.close_1600_raw.shift(1)
    closed_on_ret = sp.open_0930 / prev_c - 1.0
    closed_on_dchg = closed_on_ret * prev_c_raw * point_value

    sigma_on = ewma_sigma(closed_on_dchg, com=com, min_periods=min_periods)
    raw_w = (target_usd / sigma_on).replace([np.inf, -np.inf], np.nan)
    exp_mean = raw_w.expanding(min_periods=min_periods).mean()
    capped = np.minimum(raw_w, cap_mult * exp_mean)
    return capped.fillna(0.0)


def build_h3_meta_features(sp: pd.DataFrame) -> pd.DataFrame:
    """8 features causales conocidas a las 16:00 NY de `t` (docs/HIPOTESIS_V2.md §3)."""
    dc = sp.daily_close
    r_close = dc.pct_change()
    std21 = r_close.rolling(21, min_periods=21).std(ddof=1)
    std63 = r_close.rolling(63, min_periods=63).std(ddof=1)
    sma200 = dc.rolling(200, min_periods=200).mean()

    r_intra = sp.close_1600 / sp.open_0930 - 1.0
    r_last30 = sp.close_1600 / sp.close_1530 - 1.0

    rng_rth = (sp.rth_high - sp.rth_low).replace(0.0, np.nan)
    ibs = ((sp.close_1600 - sp.rth_low) / rng_rth).fillna(0.5).clip(0.0, 1.0)

    vol_ratio = std21 / std63.replace(0.0, np.nan)
    dist_sma200 = (dc / sma200 - 1.0) / std21.replace(0.0, np.nan)
    r_5d = dc / dc.shift(5) - 1.0

    # Retorno overnight cerrado a las 09:30 de `t` (conocido 6,5 h antes de las 16:00 de `t`)
    closed_on = sp.open_0930 / sp.close_1600.shift(1) - 1.0
    on_std21 = closed_on.rolling(21, min_periods=21).std(ddof=1).replace(0.0, np.nan)
    on_mean5_z = closed_on.rolling(5, min_periods=5).mean() / on_std21

    last30_vol_share = (sp.last30_vol / sp.rth_vol.replace(0.0, np.nan)).fillna(0.0).clip(0.0, 1.0)

    return pd.DataFrame(
        {
            "r_intra": r_intra,
            "r_last30": r_last30,
            "ibs": ibs,
            "vol_ratio": vol_ratio,
            "dist_sma200": dist_sma200,
            "r_5d": r_5d,
            "on_mean5_z": on_mean5_z,
            "last30_vol_share": last30_vol_share,
        },
        index=sp.index,
    )


def _fit_predict_model(
    model_kind: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sw_train: np.ndarray,
    X_eval: np.ndarray,
) -> np.ndarray:
    scaler = CausalZScoreScaler(clip=4.0)
    Z_tr = scaler.fit_transform(X_train)
    Z_ev = scaler.transform(X_eval)

    if model_kind == "l2":
        clf = L2LogisticClassifier(reg_lambda=10.0)
        clf.fit(Z_tr, y_train, sample_weight=sw_train)
        return clf.predict_proba(Z_ev)
    if model_kind == "xgb":
        import xgboost as xgb

        clf_xgb = xgb.XGBClassifier(
            max_depth=2,
            n_estimators=40,
            learning_rate=0.05,
            min_child_weight=30,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
            verbosity=0,
        )
        # Si todas las etiquetas son iguales, devolver probabilidad constante
        if len(np.unique(y_train)) < 2:
            return np.full(len(Z_ev), float(np.mean(y_train)))
        clf_xgb.fit(Z_tr, y_train, sample_weight=sw_train)
        return clf_xgb.predict_proba(Z_ev)[:, 1]
    raise ValueError(f"model_kind desconocido: {model_kind}")


def walk_forward_meta_h3(
    sp: pd.DataFrame,
    point_value: float,
    cost_pts: float,
    model_kind: str = "l2",
    first_test_year: int = 2018,
    embargo_bars: int = 5,
    thresholds: tuple[float, ...] = (0.45, 0.50, 0.55),
) -> pd.Series:
    """Devuelve la serie de decisiones {0.0, 1.0} en 16:00 de `t` generada en
    walk-forward anual expansivo con PurgedEmbargoSplit y pesos por unicidad."""
    s = sp.dropna(subset=["close_1600", "close_1600_raw", "open_0930", "daily_close"]).copy()
    feats = build_h3_meta_features(s)

    # Cada fila `t` opera [t 16:00 -> next_session 09:30]
    next_open = s.open_0930.shift(-1)
    next_date = pd.Series(s.index, index=s.index).shift(-1)
    fwd_ret = next_open / s.close_1600 - 1.0
    valid = fwd_ret.notna() & s.close_1600_raw.notna() & next_date.notna()
    # Exigir al menos 6 de las 8 features disponibles (tras calentamiento inicial)
    valid &= feats.notna().sum(axis=1) >= 6

    idx_valid = s.index[valid]
    if len(idx_valid) == 0:
        return pd.Series(0.0, index=sp.index)

    X_all = feats.loc[idx_valid, H3_META_FEATURES].values
    ret_all = fwd_ret.loc[idx_valid].values
    raw_all = s.loc[idx_valid, "close_1600_raw"].values
    y_all = (ret_all > (cost_pts / raw_all)).astype(float)

    t_start = pd.to_datetime(idx_valid) + pd.Timedelta(hours=16)
    t_end = pd.to_datetime(next_date.loc[idx_valid].values) + pd.Timedelta(hours=9, minutes=30)

    decisions = pd.Series(0.0, index=sp.index)
    years = sorted(set(idx_valid.year))

    for yr in years:
        if yr < first_test_year:
            continue
        test_pos = np.where(idx_valid.year == yr)[0]
        raw_train_pos = np.where(idx_valid.year < yr)[0]
        if len(test_pos) == 0 or len(raw_train_pos) < 120:
            continue

        train_pos = purge_train_indices(t_start, t_end, raw_train_pos, test_pos, embargo_bars=embargo_bars)
        if len(train_pos) < 100:
            continue

        sw_train = sample_uniqueness_weights(t_start[train_pos], t_end[train_pos])

        # Selección interna de umbral con K=4 pliegues purgados sobre train_pos
        val_probs = np.full(len(train_pos), np.nan)
        cv = PurgedEmbargoSplit(n_splits=4, embargo_bars=embargo_bars, expanding=False)
        ts_tr, te_tr = t_start[train_pos], t_end[train_pos]
        for fold_tr, fold_va in cv.split(ts_tr, te_tr):
            sw_fold = sample_uniqueness_weights(ts_tr[fold_tr], te_tr[fold_tr])
            val_probs[fold_va] = _fit_predict_model(
                model_kind,
                X_all[train_pos[fold_tr]],
                y_all[train_pos[fold_tr]],
                sw_fold,
                X_all[train_pos[fold_va]],
            )

        best_thr = 0.50
        best_sr = 0.0
        ok_va = np.isfinite(val_probs)
        if ok_va.sum() >= 60:
            va_dates = idx_valid[train_pos[ok_va]]
            va_ret = pd.Series(ret_all[train_pos[ok_va]], index=va_dates)
            va_raw = pd.Series(raw_all[train_pos[ok_va]], index=va_dates)
            for thr in thresholds:
                side_va = pd.Series((val_probs[ok_va] >= thr).astype(float), index=va_dates)
                pnl_va = roundtrip_pnl(side_va, va_ret, va_raw, point_value, cost_pts)
                sr_va = sharpe(pnl_va)
                if np.isfinite(sr_va) and sr_va > best_sr:
                    best_sr = sr_va
                    best_thr = thr

        probs_test = _fit_predict_model(
            model_kind,
            X_all[train_pos],
            y_all[train_pos],
            sw_train,
            X_all[test_pos],
        )
        decisions.loc[idx_valid[test_pos]] = (probs_test >= best_thr).astype(float)

    return decisions


def overnight_pnl_from_decision(
    sp: pd.DataFrame,
    decision_1600: pd.Series,
    point_value: float,
    cost_pts: float,
    index: pd.DatetimeIndex,
) -> pd.Series:
    """Convierte una decisión tomada en `16:00` de `t` (contratos >= 0) en PnL diario
    contabilizado en `t+1` sobre el tramo `close_1600[t] -> open_0930[t+1]`."""
    prev_close = sp.close_1600.shift(1)
    prev_close_raw = sp.close_1600_raw.shift(1)
    on_ret = sp.open_0930 / prev_close - 1.0
    side_on_exit = decision_1600.reindex(sp.index).shift(1)
    ok = side_on_exit.notna() & on_ret.notna() & prev_close_raw.notna()
    p = roundtrip_pnl(side_on_exit[ok], on_ret[ok], prev_close_raw[ok], point_value, cost_pts)
    return p.reindex(index).fillna(0.0)


def permute_weekly_activity(decision: pd.Series, rng: np.random.Generator) -> pd.Series:
    """Placebo para filtros/meta-modelos {0, 1}: permuta semanas completas de la
    máscara de decisión preservando la tasa de actividad y la autocorrelación intra-semana."""
    iso = decision.index.isocalendar()
    wk = (iso.year * 100 + iso.week).values
    blocks = [decision.values[wk == k] for k in pd.unique(wk)]
    # Agrupar bloques por longitud para poder permutar in-place sin desalinear fechas
    by_len: dict[int, list[int]] = {}
    for idx_b, blk in enumerate(blocks):
        by_len.setdefault(len(blk), []).append(idx_b)
    shuffled_blocks = list(blocks)
    for idxs in by_len.values():
        perm = rng.permutation(idxs)
        for dst, src in zip(idxs, perm):
            shuffled_blocks[dst] = blocks[src]
    return pd.Series(np.concatenate(shuffled_blocks), index=decision.index)


def max_drawdown(pnl: pd.Series) -> float:
    """Max drawdown en $ (>= 0, magnitud positiva de caída desde el máximo acumulado)."""
    if len(pnl) == 0:
        return 0.0
    eq = pnl.cumsum()
    dd = eq.cummax() - eq
    return float(dd.max())


def calmar(pnl: pd.Series, trading_days: int = 252) -> float:
    """PnL anualizado / Max Drawdown."""
    mdd = max_drawdown(pnl)
    if mdd <= 0 or len(pnl) == 0:
        return float("nan")
    ann_pnl = float(pnl.mean()) * trading_days
    return ann_pnl / mdd
