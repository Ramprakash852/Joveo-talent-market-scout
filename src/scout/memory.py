"""Long-term memory: the user's preferences across runs, in a LangGraph Store (D93).

The checkpointer and the Store remember different things:
  checkpointer  ONE run (a thread): its state after every step, so a pause or a crash resumes;
  Store         the USER across runs: a few stated preferences, under ("preferences", user id).

What is remembered, one item per preference, each saying which run taught it:
  currency   from --currency (or the web form): the salary band is also shown in it (D92);
  work_mode  from --work-mode (or the web form): it labels the request, it filters nothing;
  country    the market of the user's last finished run: offered as the default country.
Only what the user stated; never a default, never the LLM's reading of the request. Learned
by the remember_preferences node at the end of a run that produced a brief; read once per run
by assess_request and kept in the run's state, so a resumed run makes the same choices.
Used only where the request does not say, and always disclosed in the run notes.
`scout prefs` shows them; `scout prefs --forget` (or the web sidebar) clears them.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore

from scout.models import MARKETS, HiringRequest, Preferences, RequestOverrides

NAMESPACE = "preferences"
KEYS = ("currency", "work_mode", "country")
LOCAL_USER = "local"  # one person per machine; a deployment would use the signed-in user's id


def open_store(db_path: Path) -> SqliteStore:
    """A SQLite-backed Store in its own file, so preferences survive across runs and processes.
    Autocommit (isolation_level=None) is what SqliteStore expects: with Python's default it
    fails with "cannot start a transaction within a transaction" (verified)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = SqliteStore(sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None))
    store.setup()  # creates its tables once; a no-op after that
    return store


def _items(store: BaseStore, user: str) -> dict[str, dict]:
    return {item.key: item.value for item in store.search((NAMESPACE, user)) if item.key in KEYS}


def recall(store: BaseStore | None, user: str = LOCAL_USER) -> Preferences:
    """What is remembered for this user. A stored value that is no longer valid (edited by hand,
    or from an older version) is ignored, never trusted."""
    if store is None:
        return Preferences()
    values = {key: item.get("value") for key, item in _items(store, user).items()}
    return Preferences.model_validate({k: v for k, v in values.items() if isinstance(v, str)})


def learn(
    store: BaseStore | None,
    request: HiringRequest,
    overrides: RequestOverrides,
    run_id: str,
    user: str = LOCAL_USER,
) -> list[str]:
    """Remember what this finished run's user stated. Returns what changed, for the progress line."""
    if store is None:
        return []
    stated: dict[str, str | None] = {"country": request.country_code}
    if overrides.currency:
        stated["currency"] = overrides.currency
    if overrides.work_mode:  # an explicit "any" means: stop assuming a work mode
        stated["work_mode"] = None if overrides.work_mode == "any" else overrides.work_mode
    known = _items(store, user)
    changed = []
    for key, value in stated.items():
        before = known.get(key, {}).get("value")
        if value is None:
            if before is not None:
                store.delete((NAMESPACE, user), key)
                changed.append(f"{key} forgotten")
            continue
        if value != before:
            store.put(
                (NAMESPACE, user),
                key,
                {"value": value, "run": run_id, "at": datetime.now(UTC).date().isoformat()},
            )
            changed.append(f"{key} {describe(key, value)}")
    return changed


def forget(store: BaseStore, user: str = LOCAL_USER) -> int:
    """Clear every remembered preference; returns how many there were."""
    keys = list(_items(store, user))
    for key in keys:
        store.delete((NAMESPACE, user), key)
    return len(keys)


def describe(key: str, value: str) -> str:
    return MARKETS[value].name if key == "country" and value in MARKETS else value


def remembered_lines(store: BaseStore | None, user: str = LOCAL_USER) -> list[str]:
    """One line per remembered preference, for `scout prefs` and the web sidebar."""
    if store is None:
        return []
    valid = recall(store, user).model_dump()
    lines = []
    for key, item in sorted(_items(store, user).items(), key=lambda kv: KEYS.index(kv[0])):
        if valid.get(key) is None:
            continue
        name = key.replace("_", " ")
        lines.append(
            f"{name}: {describe(key, valid[key])} (from run {item.get('run', '?')}, {item.get('at', '?')})"
        )
    return lines
