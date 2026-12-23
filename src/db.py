"""SQLite history of scans (path comes from config/settings.json, relative to the project root)."""
import json
import sqlite3
from datetime import datetime, timezone

from .paths import ROOT


class ScanDB:
    def __init__(self, cfg):
        self.path = ROOT / cfg.settings["db_path"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as c:
            c.execute("CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY, ts TEXT, risk_score REAL, "
                      "risk_label TEXT, prioritizer TEXT, context TEXT)")
            c.execute("CREATE TABLE IF NOT EXISTS drifts(scan_id INTEGER, setting TEXT, rank INTEGER, "
                      "priority REAL, verified INTEGER)")

    def save(self, report: dict) -> int:
        with sqlite3.connect(self.path) as c:
            cur = c.execute("INSERT INTO scans(ts,risk_score,risk_label,prioritizer,context) VALUES(?,?,?,?,?)",
                            (datetime.now(timezone.utc).isoformat(), report["risk"]["risk_score"],
                             report["risk"]["risk_label"], report["prioritizer"], json.dumps(report["context"])))
            sid = cur.lastrowid
            ver = (report.get("verification") or {}).get("details", {})
            for r in report["ranking"]:
                v = ver.get(r["setting"], {}).get("verified")
                c.execute("INSERT INTO drifts VALUES(?,?,?,?,?)",
                          (sid, r["setting"], r["rank"], r["priority"], None if v is None else int(v)))
            return sid
