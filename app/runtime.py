"""Background maintenance: availability probes, stale-job recovery, retention.

The availability SLO (99.9 % monthly) is measured from per-minute health
probes.  Each probe exercises the same paths a request uses (SQLite read and
write plus a queue-depth check) and records one row per wall-clock minute; any
failed probe marks that minute unavailable.
"""

from __future__ import annotations

import logging
import threading
import time

from .config import settings
from .store import Store

log = logging.getLogger("sealfit.runtime")


class Maintenance:
    def __init__(self, store: Store, pool, probe_interval_s: float = 20.0):
        self.store = store
        self.pool = pool
        self.probe_interval_s = probe_interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="sealfit-maintenance", daemon=True)

    def start(self) -> None:
        self._recover_stale_jobs()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)

    def _loop(self) -> None:
        last_purge = 0.0
        while not self._stop.wait(self.probe_interval_s):
            self.probe_once()
            if time.monotonic() - last_purge > 3600.0:
                last_purge = time.monotonic()
                try:
                    removed = self.store.purge_old(settings.job_retention_hours)
                    if removed:
                        log.info("Purged %d expired jobs", removed)
                except Exception:  # pragma: no cover - defensive
                    log.exception("Job purge failed")

    def probe_once(self) -> bool:
        started = time.perf_counter()
        ok = True
        try:
            self.store.queue_depth()
            self.store.record_probe(
                ok=True, latency_ms=(time.perf_counter() - started) * 1e3
            )
        except Exception:  # pragma: no cover - defensive
            ok = False
            log.exception("Availability probe failed")
            try:
                self.store.record_probe(ok=False, latency_ms=(time.perf_counter() - started) * 1e3)
            except Exception:
                log.exception("Could not record failed probe")
        return ok

    def _recover_stale_jobs(self) -> None:
        """Jobs left queued/running by a previous process can never finish."""
        try:
            with self.store.connection() as conn:
                rows = conn.execute(
                    "SELECT id FROM jobs WHERE status IN ('queued','running')"
                ).fetchall()
            for row in rows:
                self.store.mark_failed(
                    row["id"],
                    "service_restarted",
                    "The service restarted before this fit finished; resubmit the curve.",
                )
            if rows:
                log.warning("Marked %d stale jobs as failed after restart", len(rows))
        except Exception:  # pragma: no cover - defensive
            log.exception("Stale-job recovery failed")
