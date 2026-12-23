"""ML prioritizer WITH context (comparison 4): also sees role, criticality, exposure, privileges..."""
from .ml_prioritizer import MLPrioritizer


class MLContextPrioritizer(MLPrioritizer):
    name = "ml_context"
    with_context = True
