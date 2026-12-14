"""Long-term memory: preferences in a LangGraph Store, across runs (D93)."""

from __future__ import annotations

from scout.memory import forget, learn, open_store, recall, remembered_lines
from scout.models import HiringRequest, Preferences, RequestOverrides

INDIA = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", currency="INR")


def test_a_finished_run_teaches_only_what_the_user_stated_and_it_survives_a_reopen(tmp_path):
    path = tmp_path / "prefs.sqlite"
    store = open_store(path)
    assert recall(store) == Preferences()
    learned = learn(
        store, INDIA, RequestOverrides(currency="USD", work_mode="remote", seniority="lead"), "run1"
    )
    assert learned == ["country India", "currency USD", "work_mode remote"]  # never the seniority
    again = open_store(path)  # another process, another day
    assert recall(again) == Preferences(currency="USD", work_mode="remote", country="in")
    assert remembered_lines(again) == [
        f"currency: USD (from run run1, {again.get(('preferences', 'local'), 'currency').value['at']})",
        f"work mode: remote (from run run1, {again.get(('preferences', 'local'), 'work_mode').value['at']})",
        f"country: India (from run run1, {again.get(('preferences', 'local'), 'country').value['at']})",
    ]


def test_defaults_teach_nothing_new_and_an_explicit_any_forgets_the_work_mode(tmp_path):
    store = open_store(tmp_path / "prefs.sqlite")
    learn(store, INDIA, RequestOverrides(work_mode="hybrid"), "run1")
    assert learn(store, INDIA, RequestOverrides(), "run2") == []  # same country, nothing stated
    assert learn(store, INDIA, RequestOverrides(work_mode="any"), "run3") == ["work_mode forgotten"]
    assert recall(store) == Preferences(country="in")


def test_users_are_kept_apart_and_forget_clears_one_user(tmp_path):
    store = open_store(tmp_path / "prefs.sqlite")
    learn(store, INDIA, RequestOverrides(currency="GBP"), "a", user="ana")
    learn(store, INDIA, RequestOverrides(currency="USD"), "b", user="ben")
    assert forget(store, user="ana") == 2
    assert recall(store, user="ana") == Preferences()
    assert recall(store, user="ben").currency == "USD"


def test_a_value_that_is_no_longer_valid_is_ignored_not_trusted(tmp_path):
    store = open_store(tmp_path / "prefs.sqlite")
    store.put(("preferences", "local"), "currency", {"value": "XYZ", "run": "old", "at": "2026-01-01"})
    store.put(("preferences", "local"), "country", {"value": "fr", "run": "old", "at": "2026-01-01"})
    store.put(("preferences", "local"), "work_mode", {"value": 42})
    assert recall(store) == Preferences(country="fr")
    assert remembered_lines(store) == ["country: France (from run old, 2026-01-01)"]
    assert recall(None) == Preferences() and learn(None, INDIA, RequestOverrides(), "x") == []
