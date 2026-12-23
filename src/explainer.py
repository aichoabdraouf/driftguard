"""Explains a device risk score: SHAP values (falls back to occlusion if `shap` is not installed)."""
from typing import Dict, List

import numpy as np
import pandas as pd


class Explainer:
    def __init__(self, model):
        self.model = model
        try:
            import shap
            self._exp = shap.TreeExplainer(model.gbr)
            self.backend = "shap"
        except Exception:  # shap missing or incompatible
            self._exp = None
            self.backend = "occlusion"

    def values(self, frame: pd.DataFrame) -> np.ndarray:
        """frame: snapshot-like rows. Returns an (n_rows, n_features) contribution matrix."""
        X = self.model.matrix(frame)
        if self._exp is not None:
            return np.asarray(self._exp.shap_values(X.values))
        base = self.model.gbr.predict(X.values)
        means = np.asarray(self.model.means)
        out = np.zeros(X.shape)
        for j in range(X.shape[1]):
            Z = X.values.copy()
            Z[:, j] = means[j]
            out[:, j] = base - self.model.gbr.predict(Z)
        return out

    def explain(self, frame: pd.DataFrame, top: int = 5) -> List[Dict]:
        v = self.values(frame)[0]
        X = self.model.matrix(frame).iloc[0]
        order = np.argsort(-np.abs(v))[:top]
        return [{"feature": self.model.columns[i], "value": float(X.iloc[i]),
                 "contribution": float(round(v[i], 3))} for i in order]

    def global_importance(self, frame: pd.DataFrame) -> pd.Series:
        v = np.abs(self.values(frame)).mean(axis=0)
        return pd.Series(v, index=self.model.columns).sort_values(ascending=False)
