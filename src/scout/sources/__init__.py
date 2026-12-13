"""Job sources: the live Adzuna API, or responses recorded earlier (offline)."""

from __future__ import annotations

from scout.config import Settings
from scout.sources.adzuna import AdzunaSource
from scout.sources.base import JobSource, SearchPage, SourceQuery
from scout.sources.offline import OfflineSource

__all__ = ["AdzunaSource", "JobSource", "OfflineSource", "SearchPage", "SourceQuery", "make_job_source"]


def make_job_source(settings: Settings) -> JobSource:
    """JOBS_SOURCE=adzuna (needs keys) or offline (replays .cache/recordings)."""
    if settings.jobs_source == "offline":
        return OfflineSource(settings.offline_dir)
    return AdzunaSource(settings)
