"""
Validación cruzada sin fugas para series financieras (López de Prado, AFML caps. 4 y 7):

1. PurgedEmbargoSplit:
   - Purga cualquier muestra de entrenamiento cuyo intervalo [t_start, t_end]
     solape con la ventana temporal del pliegue de validación/test.
   - Aplica un embargo posterior al pliegue de validación (en K-fold) y,
     en modo walk-forward expansivo, garantiza causalidad estricta
     (t_end < inicio del test) más separación de embargo opcional.
2. sample_uniqueness_weights:
   - Calcula la concurrencia c_t en O(N + T) y asigna a cada muestra su
     unicidad media u_i = media_{t en [s_i, e_i]}(1 / c_t), normalizada a media 1.
3. L2LogisticClassifier + CausalZScoreScaler:
   - Escalador z-score ajustado solo en entrenamiento (clip [-4, 4]) y
     regresión logística L2 por IRLS/Newton amortiguado en NumPy puro
     (sin penalizar el intercepto; reg_lambda = 1/C de scikit-learn).
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd


def purge_train_indices(
    t_start: pd.Series | pd.DatetimeIndex,
    t_end: pd.Series | pd.DatetimeIndex,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    embargo_bars: int = 5,
) -> np.ndarray:
    """Filtra `train_idx` eliminando muestras cuyo [t_start, t_end] solape con el
    rango temporal de `test_idx`, más `embargo_bars` posiciones tras el test."""
    if len(train_idx) == 0 or len(test_idx) == 0:
        return np.array([], dtype=int)

    ts = pd.to_datetime(pd.Index(t_start))
    te = pd.to_datetime(pd.Index(t_end))
    if len(ts) != len(te):
        raise ValueError("t_start y t_end deben tener la misma longitud")
    if (te < ts).any():
        raise ValueError("t_end no puede ser anterior a t_start")

    test_min_pos = int(np.min(test_idx))
    test_max_pos = int(np.max(test_idx))
    test_start_time = ts[test_idx].min()
    test_end_time = te[test_idx].max()

    cand = np.asarray(train_idx, dtype=int)
    in_test = np.isin(cand, test_idx)

    # Solape de intervalos [ts[i], te[i]] con [test_start_time, test_end_time]
    cand_ts = ts[cand]
    cand_te = te[cand]
    overlaps = (cand_ts <= test_end_time) & (cand_te >= test_start_time)

    # Embargo posterior al test (para K-fold donde hay train después del test)
    post_embargo = (cand > test_max_pos) & (cand <= test_max_pos + max(0, embargo_bars))

    # Si todo el train es anterior al test (walk-forward), exigir causalidad estricta
    # te < test_start_time y separación de embargo antes del borde de test.
    if np.all(cand < test_min_pos):
        pre_embargo = cand >= (test_min_pos - max(0, embargo_bars))
        not_closed = cand_te >= test_start_time
        drop = in_test | overlaps | pre_embargo | not_closed
    else:
        drop = in_test | overlaps | post_embargo

    return cand[~drop]


class PurgedEmbargoSplit:
    """K-Fold temporal con purga de horizontes solapados y embargo posterior.

    Si `expanding=True`, cada pliegue k (k = 1..n_splits) usa como test el bloque k
    y como candidatos de entrenamiento únicamente los bloques anteriores (0..k-1),
    purgando intervalos no cerrados antes del test y aplicando `embargo_bars`.
    """

    def __init__(self, n_splits: int = 4, embargo_bars: int = 5, expanding: bool = False) -> None:
        if n_splits < 2:
            raise ValueError("n_splits debe ser >= 2")
        if embargo_bars < 0:
            raise ValueError("embargo_bars debe ser >= 0")
        self.n_splits = n_splits
        self.embargo_bars = embargo_bars
        self.expanding = expanding

    def split(
        self,
        t_start: pd.Series | pd.DatetimeIndex,
        t_end: pd.Series | pd.DatetimeIndex,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        ts = pd.to_datetime(pd.Index(t_start))
        te = pd.to_datetime(pd.Index(t_end))
        n = len(ts)
        if n != len(te):
            raise ValueError("t_start y t_end deben tener la misma longitud")
        if not ts.is_monotonic_increasing:
            raise ValueError("t_start debe estar ordenado cronológicamente")

        all_idx = np.arange(n, dtype=int)
        if self.expanding:
            blocks = np.array_split(all_idx, self.n_splits + 1)
            for k in range(1, self.n_splits + 1):
                test_idx = blocks[k]
                raw_train = np.concatenate(blocks[:k])
                train_idx = purge_train_indices(ts, te, raw_train, test_idx, self.embargo_bars)
                if len(train_idx) > 0 and len(test_idx) > 0:
                    yield train_idx, test_idx
        else:
            folds = np.array_split(all_idx, self.n_splits)
            for test_idx in folds:
                raw_train = all_idx[~np.isin(all_idx, test_idx)]
                train_idx = purge_train_indices(ts, te, raw_train, test_idx, self.embargo_bars)
                if len(train_idx) > 0 and len(test_idx) > 0:
                    yield train_idx, test_idx


def sample_uniqueness_weights(
    t_start: pd.Series | pd.DatetimeIndex,
    t_end: pd.Series | pd.DatetimeIndex,
    timeline: pd.DatetimeIndex | None = None,
) -> np.ndarray:
    """Pesos por unicidad media u_i en [t_start_i, t_end_i], normalizados a media 1.0.

    Complejidad O(N log T + T) mediante array de diferencias e integral acumulada
    de 1 / concurrencia. Dos intervalos [a, b] y [b, c] que solo comparten el instante
    exacto de relevo (cierre en b y nueva entrada en b o después) NO solapan: el tramo
    activo de una operación con inicio < fin se modela como [t_start, t_end) en la
    rejilla de instantes ordenados; si t_start == t_end ocupa ese único punto.
    """
    ts = pd.to_datetime(pd.Index(t_start))
    te = pd.to_datetime(pd.Index(t_end))
    n = len(ts)
    if n == 0:
        return np.array([], dtype=float)
    if n != len(te):
        raise ValueError("t_start y t_end deben tener la misma longitud")
    if (te < ts).any():
        raise ValueError("t_end no puede ser anterior a t_start")

    if timeline is not None:
        grid = pd.to_datetime(pd.Index(timeline)).unique().sort_values()
        # Asegurar que todos los bordes están representados
        grid = grid.union(ts).union(te).sort_values()
    else:
        grid = ts.union(te).sort_values()

    m = len(grid)
    s_pos = np.searchsorted(grid.asi8, ts.asi8)
    e_pos = np.searchsorted(grid.asi8, te.asi8)
    # Si s_pos == e_pos (operación instantánea), cubrir [s_pos, s_pos + 1)
    e_excl = np.where(e_pos > s_pos, e_pos, s_pos + 1)

    diff = np.zeros(m + 2, dtype=np.int64)
    np.add.at(diff, s_pos, 1)
    np.add.at(diff, e_excl, -1)
    concurrency = np.cumsum(diff[:-1])

    inv_c = np.where(concurrency > 0, 1.0 / np.maximum(concurrency, 1), 0.0)
    prefix = np.concatenate(([0.0], np.cumsum(inv_c)))

    lengths = np.maximum(e_excl - s_pos, 1)
    u = (prefix[e_excl] - prefix[s_pos]) / lengths
    mean_u = float(np.mean(u))
    return u / mean_u if mean_u > 0 else np.ones(n, dtype=float)


class CausalZScoreScaler:
    """Estandarización z-score ajustada solo sobre X_train, con clip y NaN -> 0."""

    def __init__(self, clip: float = 4.0) -> None:
        self.clip = clip
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "CausalZScoreScaler":
        X = np.asarray(X, dtype=float)
        self.mean_ = np.nanmean(X, axis=0)
        self.mean_ = np.where(np.isnan(self.mean_), 0.0, self.mean_)
        sd = np.nanstd(X, axis=0, ddof=1)
        self.std_ = np.where(np.isnan(sd) | (sd < 1e-12), 1.0, sd)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("CausalZScoreScaler no ajustado")
        Z = (np.asarray(X, dtype=float) - self.mean_) / self.std_
        Z = np.where(np.isfinite(Z), Z, 0.0)
        return np.clip(Z, -self.clip, self.clip)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class L2LogisticClassifier:
    """Regresión logística binaria con penalización L2 (intercepto libre) por Newton-IRLS."""

    def __init__(self, reg_lambda: float = 10.0, max_iter: int = 50, tol: float = 1e-8) -> None:
        if reg_lambda <= 0:
            raise ValueError("reg_lambda debe ser > 0")
        self.reg_lambda = float(reg_lambda)
        self.max_iter = max_iter
        self.tol = tol
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clip = np.clip(z, -35.0, 35.0)
        return 1.0 / (1.0 + np.exp(-z_clip))

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "L2LogisticClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n, d = X.shape
        if len(y) != n:
            raise ValueError("X e y deben tener el mismo número de filas")

        sw = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float).ravel()
        sw = np.maximum(sw, 0.0)
        if sw.sum() <= 0:
            sw = np.ones(n, dtype=float)
        sw = sw * (n / sw.sum())

        Xb = np.column_stack([X, np.ones(n, dtype=float)])
        theta = np.zeros(d + 1, dtype=float)
        p_bar = float(np.clip(np.average(y, weights=sw), 1e-4, 1.0 - 1e-4))
        theta[-1] = np.log(p_bar / (1.0 - p_bar))

        pen = np.diag(np.append(np.full(d, self.reg_lambda, dtype=float), 0.0))

        for _ in range(self.max_iter):
            p = self._sigmoid(Xb @ theta)
            grad = Xb.T @ (sw * (p - y)) + pen @ theta
            if float(np.max(np.abs(grad))) < self.tol:
                break
            w_irls = sw * np.maximum(p * (1.0 - p), 1e-6)
            H = (Xb.T * w_irls) @ Xb + pen
            step = np.linalg.solve(H + 1e-9 * np.eye(d + 1), grad)
            theta -= step
            if float(np.max(np.abs(step))) < self.tol:
                break

        self.coef_ = theta[:d]
        self.intercept_ = float(theta[d])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("L2LogisticClassifier no ajustado")
        X = np.asarray(X, dtype=float)
        return self._sigmoid(X @ self.coef_ + self.intercept_)
