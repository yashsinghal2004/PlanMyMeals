"""CI gate: fail the build if evaluation quality regresses below these floors."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Optional argument: the directory holding results.json (default: evals/).
_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
r = json.loads((_DIR / "results.json").read_text(encoding="utf-8"))
hybrid = r["retrieval"]["configs"]["Hybrid (BM25 + fuzzy, RRF)"]
decision = r["retrieval"]["decision"]
extraction = r["extraction"][0]
planner = r["planner"]


def pct(s: str) -> float:
    return float(s.rstrip("%"))


checks = {
    "hybrid retrieval top-1 >= 95%": hybrid["top1"] >= 0.95,
    "hybrid retrieval recall@3 >= 98%": hybrid["recall@3"] >= 0.98,
    "hybrid is never worse than fuzzy-only": hybrid["top1"] >= r["retrieval"]["configs"]["Fuzzy only"]["top1"],
    "auto-resolve precision == 100%": decision["auto_resolve_precision"] == 1.0,
    "unknown foods never silently logged": decision["unknown_not_silently_logged"].split("/")[0]
    == decision["unknown_not_silently_logged"].split("/")[1],
    "extraction intent accuracy >= 95%": extraction["intent_accuracy"] >= 0.95,
}
conf = r["confidence"]
checks["confidence model out-of-fold ROC-AUC >= 0.95"] = conf["oof_roc_auc"] >= 0.95
checks["confidence model beats the fuzzy-score baseline"] = conf["oof_roc_auc"] > conf["baseline_fuzzy_roc_auc"]
checks["confidence model ECE <= 0.10 (calibrated)"] = conf["oof_ece"] <= 0.10
for mode in ("algorithmic planner (no LLM)", "adversarial LLM proposals (stress test)"):
    m = planner[mode]
    checks[f"[{mode}] zero hard-constraint violations"] = m["hard constraint violations"] == 0
    checks[f"[{mode}] mean calorie error <= 3%"] = pct(m["calorie error, mean"]) <= 3.0
    checks[f"[{mode}] >= 95% of plans within 10% of target"] = pct(m["plans within 10% of calorie target"]) >= 95.0
adv = planner["adversarial LLM proposals (stress test)"]["unsafe foods proposed / blocked"].split(" / ")
checks["every unsafe LLM proposal blocked"] = adv[0] == adv[1]

failed = [name for name, ok in checks.items() if not ok]
for name, ok in checks.items():
    print(("PASS " if ok else "FAIL ") + name)
sys.exit(1 if failed else 0)
