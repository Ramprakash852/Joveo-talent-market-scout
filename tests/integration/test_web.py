"""The web UI, run headless by Streamlit's own test runner: both pauses, then the brief.

The page drives the real graph and checkpointer; only the LLMs and the job source are fakes.
"""

from __future__ import annotations

import pytest

pytest.importorskip("streamlit")

import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from scout import web_support  # noqa: E402
from scout.config import REPO_ROOT  # noqa: E402
from scout.models import Posting  # noqa: E402
from scout.state import ScoutContext  # noqa: E402
from tests.fakes import (  # noqa: E402
    FakeSource,
    assessment,
    default_planner,
    fake_bundle,
    fake_model,
    plan_reply,
    question,
)

PAGE = str(REPO_ROOT / "src" / "scout" / "web.py")


@pytest.fixture
def page(settings, monkeypatch):
    """The page with fake models and postings; a fresh cache so no earlier test's graph is reused."""
    ads = [Posting(id=f"s{i:03d}", title="Software Engineer", company=f"Co {i}") for i in range(40)]
    asks = assessment(
        role="Engineer", location="Texas", country="us", scope="region",
        questions=[
            question("role", "Which engineer?", ["Software Engineer", "Civil Engineer"], "Software Engineer"),
            question("location", "Which area?", ["All of Texas", "Austin"], "All of Texas"),
        ],
    )  # fmt: skip
    clear = assessment(role="Software Engineer", location="Texas", country="us", scope="region")
    bundle = fake_bundle(
        fake_model(asks, clear), default_planner(plan_reply(("Software Engineer",), "Texas"))
    )
    monkeypatch.setattr(web_support, "load_base_settings", lambda: settings)
    monkeypatch.setattr(
        web_support,
        "make_context",
        lambda s, source: ScoutContext(settings=s, llms=bundle, job_source=FakeSource(ads)),
    )
    st.cache_resource.clear()
    app = AppTest.from_file(PAGE, default_timeout=60)
    app.run()
    return app


def labelled(app, label):
    return next(b for b in app.button if b.label == label)


def test_the_start_page_defaults_to_free_offline_data_and_live_needs_a_confirmation(page):
    assert page.title[0].value == "Talent Market Scout"
    assert page.sidebar.radio(key="source").value == "offline"
    assert page.sidebar.expander[0].label.startswith("Searches saved for offline (")
    page.sidebar.radio(key="source").set_value("adzuna").run()
    assert page.sidebar.checkbox(key="live_ok").value is False
    assert "Live searches spend Adzuna API calls" in page.sidebar.warning[0].value


def card_text(app) -> str:
    return " ".join(str(m.value) for m in app.markdown) + " " + " ".join(str(c.value) for c in app.caption)


def test_a_run_through_both_pauses_to_the_brief(page):
    page.text_input(key="request").input("Engineer, Texas")
    labelled(page, "Start").click().run()
    assert page.subheader[0].value == "I need 2 detail(s) before searching"
    assert [r.value for r in page.radio if r.key.startswith("pick-")] == ["Software Engineer", "All of Texas"]
    assert "Waiting for your answers" in card_text(page)  # the role card, before anything is settled

    labelled(page, "Continue").click().run()  # the defaults, as pressing Enter in the CLI
    assert page.subheader[0].value == "Check the search before it runs"
    assert page.multiselect[0].value == ["Software Engineer"]  # the titles, as chips
    text = card_text(page)
    assert "Waiting for you to check the search" in text
    assert "Software Engineer" in text and "Texas, United States (region)" in text  # the role card
    assert "Asked: Which engineer? → Software Engineer" in text  # the decisions card
    assert "You asked for: Engineer, Texas" in text  # the role card: the request itself
    assert "Free: an offline replay of saved ads, no API calls." in text  # the cost, before it runs

    labelled(page, "Search").click().run()
    assert not page.exception
    tabs = [t.label for t in page.tabs]
    assert tabs[:2] == ["Brief", "Run notes"] and tabs[2].startswith("Evidence (")
    assert tabs[3:] == ["Hiring plan (draft)", "JSON"]
    assert [m.label for m in page.metric] == ["Postings for this job", "Employers hiring", "Median pay"]
    text = card_text(page)
    assert "Brief ready" in text
    assert "Search: Software Engineer" in text and "approved by you" in text
    assert "The search was not broadened." in text
    assert "**What the agent did**" in text and "Searches: 1 search, not broadened." in text
    assert text.count("Data: Live: the Adzuna API") == 1  # the fake source counts as live
    assert "Talent market brief: Software Engineer in Texas, United States" in text
    assert "Which engineer? → Software Engineer" in text  # the answers reached the run notes
    assert "# Draft hiring plan: Software Engineer" in text  # the plan tab, from the brief's own figures


def test_the_search_card_takes_new_titles_as_chips_and_says_it_was_edited(page):
    page.text_input(key="request").input("Engineer, Texas")
    labelled(page, "Start").click().run()
    labelled(page, "Continue").click().run()
    page.multiselect[0].set_value(["Software Engineer", "Backend Engineer"])  # in the form: sent on submit
    labelled(page, "Search").click().run()
    assert not page.exception
    text = card_text(page)
    assert "Software Engineer, Backend Engineer" in text and "edited and approved by you" in text


def test_the_search_card_shows_the_live_budget(page, settings):
    page.sidebar.radio(key="source").set_value("adzuna").run()
    page.sidebar.checkbox(key="live_ok").check().run()
    page.text_input(key="request").input("Engineer, Texas")
    labelled(page, "Start").click().run()
    labelled(page, "Continue").click().run()
    assert f"At most {settings.adzuna_max_calls_per_run} Adzuna API calls for this run" in card_text(page)


def test_a_saved_run_can_be_reopened_by_its_thread_id(page):
    page.text_input(key="request").input("Engineer, Texas")
    labelled(page, "Start").click().run()
    thread = page.session_state["thread"]
    labelled(page, "New run").click().run()
    assert "thread" not in page.session_state
    page.sidebar.text_input(key="reopen").input(thread)
    labelled(page, "Open").click().run()
    assert page.subheader[0].value == "I need 2 detail(s) before searching"  # read back from the checkpoint


def test_the_sidebar_shows_what_is_remembered_and_can_forget_it(page, settings):
    from scout.memory import learn, open_store, recall
    from scout.models import HiringRequest, RequestOverrides

    india = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", currency="INR")
    store = open_store(settings.preferences_db)
    learn(store, india, RequestOverrides(currency="USD"), "earlier")
    page.run()
    box = next(e for e in page.sidebar.expander if e.label.startswith("Remembered about you"))
    assert box.label == "Remembered about you (2)"
    assert "currency: USD (from run earlier" in box.markdown[0].value
    labelled(page, "Forget them").click().run()
    assert recall(store).currency is None
    assert next(e for e in page.sidebar.expander if e.label.startswith("Remembered")).label.endswith("(0)")
