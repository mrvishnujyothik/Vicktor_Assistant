#!/usr/bin/env python3
"""Print the performance report and the improvement backlog from the recorded telemetry.   scripts/performance_report.py [days]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.system.backlog import Backlog  # noqa: E402
from backend.system.detector import Detector  # noqa: E402
from backend.system.insights import Insights  # noqa: E402
from backend.system.telemetry import Telemetry  # noqa: E402

root = Path(__file__).resolve().parents[1] / "data"
tel, bl = Telemetry(root / "telemetry.db"), Backlog(root / "backlog.json")
tel.import_history(root / "history.jsonl")
days = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
print(Insights(tel, bl, Detector(tel, bl)).report(days))
ins = Insights(tel, bl, Detector(tel, bl))
for i in bl.open_issues():
    print(f"\n{i.id}  [{i.severity}] {i.title}   (priority {i.priority()}, seen {i.occurrences}x, status {i.status})")
    for e in i.evidence:
        print("   evidence:", e)
    print("   cause:   ", i.suspected_cause)
    print("   proposal:", i.proposed_solution)
    print("   benefit: ", i.expected_benefit)
    print(f"   priority: {i.priority()}  (severity {i.severity}, impact {round(100 * i.impact)}%, seen {i.occurrences}x, cost {i.cost}, risk {i.risk})")
print("\n" + ins.blind_spots_text())
