"""Collector: asks a System for its current raw state."""
from typing import Dict


class SettingsCollector:
    def __init__(self, system):
        self.system = system

    def collect(self) -> Dict:
        return self.system.read_state()  # always a fresh read
