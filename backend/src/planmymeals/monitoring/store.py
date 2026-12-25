"""Persistence + facade for monitoring events. Writes are buffered and best-effort: monitoring must never break a
request. Only scalars/labels are stored (no message text, no user id)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from planmymeals.core.metrics import Metrics
from planmymeals.db.models import MonitorEventRow
from planmymeals.monitoring.drift import Baseline, DriftReport, build_report

log = logging.getLogger(__name__)
CONTINUOUS = {"retrieval_fuzzy", "retrieval_confidence"}
MAX_BUFFER = 5000


class Monitor:
    def __init__(
        self,
        sm: async_sessionmaker,
        metrics: Metrics,
        baseline: Baseline | None,
        *,
        enabled: bool = True,
        window: int = 1000,
        min_events: int = 50,
        psi_alert: float = 0.25,
    ) -> None:
        self.sm, self.metrics, self.baseline = sm, metrics, baseline
        self.enabled, self.window, self.min_events, self.psi_alert = enabled, window, min_events, psi_alert
        self._buffer: list[MonitorEventRow] = []

    # -- recording (synchronous, in-memory: adds no I/O to the request path) ----------------------------------
    def _add(self, signal: str, value: float | None = None, label: str | None = None) -> None:
        if self.enabled and len(self._buffer) < MAX_BUFFER:
            self._buffer.append(MonitorEventRow(signal=signal, value=value, label=label))

    def record_retrieval(self, status: str, fuzzy: float | None, confidence: float | None) -> None:
        self.metrics.retrieval_outcomes.labels(status).inc()
        self._add("retrieval_status", label=status)
        if fuzzy is not None:
            self._add("retrieval_fuzzy", value=fuzzy)
        if confidence is not None:
            self.metrics.retrieval_confidence.observe(confidence)
            self._add("retrieval_confidence", value=confidence)

    def record_intent(self, intent: str) -> None:
        if not intent:
            return
        if intent.startswith("safety:"):
            self.metrics.guardrail_events.labels(intent.removeprefix("safety:")).inc()
        label = "safety" if intent.startswith("safety:") else intent
        self.metrics.intents.labels(label).inc()
        self._add("intent", label=label)

    # -- persistence --------------------------------------------------------------------------------------------
    async def flush(self) -> int:
        batch, self._buffer = self._buffer, []
        if not batch:
            return 0
        try:
            async with self.sm() as session, session.begin():
                session.add_all(batch)
        except Exception:  # noqa: BLE001
            log.warning("could not persist %d monitoring events", len(batch), exc_info=True)
            return 0
        return len(batch)

    async def recent(self) -> dict[str, list]:
        """The most recent `window` events per signal, oldest first."""
        out: dict[str, list] = {}
        async with self.sm() as session:
            for signal in ("retrieval_fuzzy", "retrieval_confidence", "retrieval_status", "intent"):
                rows = (
                    await session.execute(
                        select(MonitorEventRow.value, MonitorEventRow.label)
                        .where(MonitorEventRow.signal == signal)
                        .order_by(MonitorEventRow.id.desc())
                        .limit(self.window)
                    )
                ).all()
                out[signal] = [(v if signal in CONTINUOUS else lbl) for v, lbl in reversed(rows)]
        return out

    async def report(self) -> DriftReport | None:
        if not self.baseline:
            return None
        await self.flush()
        report = build_report(self.baseline, await self.recent(), min_events=self.min_events, alert=self.psi_alert)
        for s in report.signals:
            if s.psi is not None:
                self.metrics.drift_psi.labels(s.signal).set(s.psi)
            self.metrics.drift_alert.labels(s.signal).set(1 if s.severity == "alert" else 0)
        if report.should_retrain:
            log.warning("drift alert on %s", report.alerting, extra={"baseline": report.baseline_version})
        return report

    async def prune(self, keep_days: int = 30) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(days=keep_days)
        async with self.sm() as session, session.begin():
            res = await session.execute(delete(MonitorEventRow).where(MonitorEventRow.created_at < cutoff))
        return res.rowcount or 0
