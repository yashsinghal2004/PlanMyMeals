"""Operator CLI for drift. Exit code 3 = drift alert (so a scheduler can chain `drift && retrain`).

python -m planmymeals.monitoring.cli report            # print the drift report (JSON)
python -m planmymeals.monitoring.cli snapshot-baseline # make the current production window the new reference
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from sqlalchemy.exc import OperationalError

from planmymeals.core.config import get_settings
from planmymeals.core.metrics import Metrics
from planmymeals.db.session import create_engine, create_sessionmaker
from planmymeals.monitoring.drift import PACKAGED_BASELINE, Baseline
from planmymeals.monitoring.store import Monitor


async def _run(command: str) -> int:
    s = get_settings()
    engine = create_engine(s.database_url)
    try:
        mon = Monitor(
            create_sessionmaker(engine),
            Metrics(),
            Baseline.load(),
            window=s.drift_window,
            min_events=s.drift_min_events,
            psi_alert=s.drift_psi_alert,
        )
        if command == "snapshot-baseline":
            cur = await mon.recent()
            if min(len(v) for v in cur.values()) < s.drift_min_events:
                print("not enough production events to snapshot a baseline", file=sys.stderr)
                return 2
            from datetime import datetime, timezone

            Baseline(
                version="prod-" + datetime.now(timezone.utc).strftime("%Y%m%d"),
                retrieval_fuzzy=cur["retrieval_fuzzy"],
                retrieval_confidence=cur["retrieval_confidence"],
                retrieval_status=cur["retrieval_status"],
                intent=cur["intent"],
            ).save(PACKAGED_BASELINE)
            print(f"baseline written to {PACKAGED_BASELINE}")
            return 0
        try:
            report = await mon.report()
        except OperationalError:
            print("monitor_events table missing: run `alembic upgrade head` first", file=sys.stderr)
            return 2
        if report is None:
            print("no baseline available", file=sys.stderr)
            return 2
        print(json.dumps(report.to_dict(), indent=2))
        return 3 if report.should_retrain else 0
    finally:
        await engine.dispose()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["report", "snapshot-baseline"])
    raise SystemExit(asyncio.run(_run(ap.parse_args().command)))


if __name__ == "__main__":
    main()
