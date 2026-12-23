"""Builds and validates the context vector (role, criticality, exposure, privileges, ...)."""
from typing import Dict

from .features import CTX_CAT, CTX_NUM


class ContextBuilder:
    def __init__(self, cfg):
        self.cfg = cfg
        self.schema = cfg.context_schema

    def build(self, profile: Dict = None) -> Dict:
        p = dict(profile if profile is not None else self.cfg.asset_profile)
        ctx = {}
        for name, allowed in CTX_CAT.items():
            if p.get(name) not in allowed:
                raise ValueError(f"{name}={p.get(name)!r} not in {allowed}")
            ctx[name] = p[name]
        for name in CTX_NUM:
            lo, hi = self.schema["numeric"][name]
            if not (lo <= p.get(name, -1) <= hi):
                raise ValueError(f"{name}={p.get(name)!r} outside [{lo}, {hi}]")
            ctx[name] = int(p[name])
        return ctx
