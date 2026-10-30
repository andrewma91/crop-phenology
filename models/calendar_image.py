from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHAS = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6]
CALENDARS = ("cubic", "isotonic")


class Calendar:
    def __init__(self, kind: str = "cubic"):
        if kind not in CALENDARS:
            raise ValueError(f"must be one of {CALENDARS}, got {kind!r}")
        self.kind = kind

    def _design(self, doy):
        z = (np.asarray(doy, float) - self.mu_) / self.sd_
        return np.c_[np.ones(len(z)), z, z ** 2, z ** 3]

    def fit(self, doy, y):
        doy, y = np.asarray(doy, float), np.asarray(y, float)
        if self.kind == "cubic":
            self.mu_, self.sd_ = doy.mean(), doy.std() + 1e-9
            self.coef_, *_ = np.linalg.lstsq(self._design(doy), y, rcond=None)
        else:
            self.iso_ = IsotonicRegression(out_of_bounds="clip").fit(doy, y)
        return self

    def predict(self, doy):
        if self.kind == "cubic":
            return self._design(doy) @ self.coef_
        return self.iso_.predict(np.asarray(doy, float))

def cross_fitted_calendar(kind, doy, y, groups, k=4):
    doy, y, groups = np.asarray(doy, float), np.asarray(y, float), np.asarray(groups)
    out = np.zeros(len(y))
    n_groups = len(np.unique(groups))
    for tr, te in GroupKFold(max(2, min(k, n_groups))).split(doy, y, groups):
        out[te] = Calendar(kind).fit(doy[tr], y[tr]).predict(doy[te])
    return out

class CalendarPlusImage:
    def __init__(self, calendar: str = "cubic", alphas=ALPHAS, inner_folds: int = 4, clip: bool = True):
        self.calendar, self.alphas, self.inner_folds, self.clip = calendar, list(alphas), inner_folds, clip

    def fit(self, doy, y, F, groups):
        doy, y, F, groups = np.asarray(doy, float), np.asarray(y, float), np.asarray(F, float), np.asarray(groups)
        self.calendar_ = Calendar(self.calendar).fit(doy, y)
        resid = y - cross_fitted_calendar(self.calendar, doy, y, groups, self.inner_folds)
        n_groups = len(np.unique(groups))
        self.search_ = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": self.alphas}, cv=GroupKFold(max(2, min(self.inner_folds, n_groups))), scoring="neg_mean_absolute_error").fit(F, resid, groups=groups)
        self.best_alpha_ = self.search_.best_params_["ridge__alpha"]
        return self

    def predict_calendar(self, doy):
        p = self.calendar_.predict(doy)
        return np.clip(p, 0.0, 1.0) if self.clip else p

    def predict(self, doy, F):
        p = self.calendar_.predict(doy) + self.search_.predict(np.asarray(F, float))
        return np.clip(p, 0.0, 1.0) if self.clip else p

def paired_mae_gain_ci(err_base, err_new, groups, n_boot=2000, seed=0):
    diff = np.asarray(err_base) - np.asarray(err_new)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    vals = [diff[np.concatenate([idx_by[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])].mean()
            for _ in range(n_boot)]
    return float(diff.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def cv_evaluate(doy, y, feature_sets: dict, groups, n_splits=6, calendars=CALENDARS):
    doy, y, groups = np.asarray(doy, float), np.asarray(y, float), np.asarray(groups)
    n = len(y)
    out = {"cal": {k: np.zeros(n) for k in calendars},
           "method": {(k, nm): np.zeros(n) for k in calendars for nm in feature_sets},
           "alphas": {(k, nm): [] for k in calendars for nm in feature_sets}}
    for tr, te in GroupKFold(min(n_splits, len(np.unique(groups)))).split(doy, y, groups):
        for kind in calendars:
            for nm, F in feature_sets.items():
                m = CalendarPlusImage(kind).fit(doy[tr], y[tr], F[tr], groups[tr])
                out["method"][(kind, nm)][te] = m.predict(doy[te], F[te])
                out["alphas"][(kind, nm)].append(m.best_alpha_)
            out["cal"][kind][te] = np.clip(Calendar(kind).fit(doy[tr], y[tr]).predict(doy[te]), 0.0, 1.0)
    return out
