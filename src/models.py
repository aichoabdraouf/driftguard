"""Gradient-boosting models used by the ML prioritizers and the impact analyzer."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from .features import device_frame, item_frame


def _gbr(cfg):
    m = cfg.settings["model"]
    return GradientBoostingRegressor(n_estimators=m["n_estimators"], max_depth=m["max_depth"],
                                     learning_rate=m["learning_rate"], subsample=m["subsample"],
                                     random_state=cfg.settings["seed"])


class DeviceRiskModel:
    """Predicts the device risk score (0-100) from drift flags + measurements (+ context)."""

    def __init__(self, cfg, with_context: bool):
        self.cfg, self.with_context = cfg, with_context
        self.gbr = _gbr(cfg)
        self.columns = None

    def fit(self, snaps: pd.DataFrame):
        X = device_frame(snaps, self.with_context)
        self.columns = list(X.columns)
        self.means = X.mean().values
        self.gbr.fit(X.values, snaps["risk_score_gt"].values)
        return self

    def matrix(self, snaps: pd.DataFrame) -> pd.DataFrame:
        return device_frame(snaps, self.with_context)[self.columns]

    def predict(self, snaps: pd.DataFrame) -> np.ndarray:
        return np.clip(self.gbr.predict(self.matrix(snaps).values), 0, 100)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


class ItemRankModel:
    """Predicts the priority (0-100) of ONE drift item inside a device."""

    def __init__(self, cfg, with_context: bool):
        self.cfg, self.with_context = cfg, with_context
        self.gbr = _gbr(cfg)
        self.columns = None

    def fit(self, items: pd.DataFrame):
        X = item_frame(items, self.with_context)
        self.columns = list(X.columns)
        self.gbr.fit(X.values, items["item_score_gt"].values)
        return self

    def predict(self, items: pd.DataFrame) -> np.ndarray:
        X = item_frame(items, self.with_context)[self.columns]
        return np.clip(self.gbr.predict(X.values), 0, 100)
