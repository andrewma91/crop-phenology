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
