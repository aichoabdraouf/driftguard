"""Device-level risk: score, label, SHAP drivers and 'what if I fix this?' (counterfactual) per drift."""
from typing import Dict, List

import pandas as pd

from .explainer import Explainer
from .features import FIX_EFFECT, derive_flags
from .models import DeviceRiskModel


class ImpactAnalyzer:
    def __init__(self, cfg, model: DeviceRiskModel):
        self.cfg, self.model = cfg, model
        self.explainer = Explainer(model)

    def _frame(self, state: Dict, context: Dict) -> pd.DataFrame:
        row = {**state, **derive_flags(state, self.cfg.thresholds), **context}
        return pd.DataFrame([row])

    def analyze(self, state: Dict, context: Dict, violations: List) -> Dict:
        frame = self._frame(state, context)
        score = float(self.model.predict(frame)[0])
        what_if = {}
        for v in violations:
            fixed = {**state, **FIX_EFFECT.get(v.setting, {})}
            s2 = float(self.model.predict(self._frame(fixed, context))[0])
            what_if[v.setting] = round(score - s2, 2)  # drop in risk if this single item is fixed
        return {"risk_score": round(score, 2), "risk_label": self.cfg.label_for(score),
                "drivers": self.explainer.explain(frame, top=5), "explanation_backend": self.explainer.backend,
                "risk_drop_if_fixed": what_if}
