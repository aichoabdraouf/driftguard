"""Systems DriftGuard can read from and act on.
SimulatedSystem: in-memory machine (works anywhere, e.g. Colab).
WindowsSystem  : the real machine (run as Administrator on Windows 11)."""
import json
import os
import subprocess
from dataclasses import dataclass
from typing import Dict, Iterable

from .features import FIX_EFFECT, STATE_KEYS, load_snapshots
from .paths import PS1

@dataclass
class CommandResult:
    setting: str
    exit_code: int
    message: str


class BaseSystem:
    def read_state(self) -> Dict:
        raise NotImplementedError

    def run_fix(self, setting: str, command: str) -> CommandResult:
        raise NotImplementedError


class SimulatedSystem(BaseSystem):
    def __init__(self, state: Dict, unreliable: Iterable[str] = ()):
        missing = [k for k in STATE_KEYS if k not in state]
        if missing:
            raise ValueError(f"state is missing keys: {missing}")
        self._state = {k: state[k] for k in STATE_KEYS}
        self.unreliable = set(unreliable)  # fixes that report success but change nothing

    @classmethod
    def from_snapshot(cls, snapshot_id: str, unreliable: Iterable[str] = ()):
        snaps = load_snapshots()
        row = snaps[snaps.snapshot_id == snapshot_id]
        if row.empty:
            raise KeyError(f"unknown snapshot {snapshot_id}")
        return cls(row.iloc[0].to_dict(), unreliable), row.iloc[0].to_dict()

    def read_state(self) -> Dict:
        return dict(self._state)

    def run_fix(self, setting: str, command: str) -> CommandResult:
        if setting in self.unreliable:
            return CommandResult(setting, 0, "OK (reported)")  # lies: nothing changed
        self._state.update(FIX_EFFECT.get(setting, {}))
        return CommandResult(setting, 0, "OK")


class WindowsSystem(BaseSystem):
    def read_state(self) -> Dict:
        if os.name != "nt":
            raise RuntimeError("WindowsSystem works only on Windows. Use SimulatedSystem elsewhere.")
        out = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(PS1)],
                             capture_output=True, text=True, timeout=120)
        if out.returncode != 0:
            raise RuntimeError(f"PowerShell failed: {out.stderr.strip()}")
        data = json.loads(out.stdout)
        optional = {"audit_policy_disabled"}  # auditpol output depends on the Windows language
        bad = [k for k in STATE_KEYS if data.get(k) is None and k not in optional]
        if bad:
            raise RuntimeError(f"Could not read {bad}. Run PowerShell as Administrator.")
        for k in optional:
            if data.get(k) is None:
                data[k] = 0
        return {k: data[k] for k in STATE_KEYS}

    def run_fix(self, setting: str, command: str) -> CommandResult:
        if os.name != "nt":
            raise RuntimeError("WindowsSystem works only on Windows.")
        p = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
                           capture_output=True, text=True, timeout=120)
        return CommandResult(setting, p.returncode, (p.stdout or p.stderr).strip()[:300])
