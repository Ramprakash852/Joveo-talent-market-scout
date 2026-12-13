"""The failure-mode matrix (docs/FAILURES.md) cites the test behind each row: they must exist."""

from __future__ import annotations

import re

from scout.config import REPO_ROOT


def test_every_test_cited_in_the_failure_matrix_exists():
    text = (REPO_ROOT / "docs" / "FAILURES.md").read_text(encoding="utf-8")
    cited, missing = 0, []
    for row in text.splitlines():
        last = None
        for match in re.finditer(r"`((?:unit|integration)/[\w./]+\.py|…)::(\w+)`", row):
            path, name = match.groups()
            path = last if path == "…" else path
            last = path
            cited += 1
            source = (REPO_ROOT / "tests" / path).read_text(encoding="utf-8")
            if not re.search(rf"^def {name}\(", source, re.MULTILINE):
                missing.append(f"{path}::{name}")
    assert cited > 30 and missing == []
