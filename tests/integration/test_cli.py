"""The CLI, driven through Typer's test runner (offline, no keys)."""

from __future__ import annotations

import re

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

import scout.cli as cli
from scout import graph as graph_module
from scout.models import Brief, HiringPlan
from tests.fakes import assessment, clear_bundle, default_planner, fake_bundle, fake_model, question

runner = CliRunner()


@pytest.fixture
def use_settings(settings, monkeypatch):
    monkeypatch.setattr(cli, "load_settings", lambda **_: settings)
    monkeypatch.setattr(cli, "build_llms", lambda _settings: clear_bundle())  # fresh fake per run
    return settings


def _thread_id(output: str) -> str:
    return re.search(r"thread ([0-9a-f]{12})", output).group(1)


def test_run_executes_end_to_end_and_saves_the_brief(use_settings):
    result = runner.invoke(cli.app, ["run", "Data Analyst, Bangalore", "--yes"])
    assert result.exit_code == 0, result.output
    assert "render_brief" in result.output
    assert "Talent market brief: Data Analyst in Bangalore, India" in result.output
    folder = use_settings.runs_dir / _thread_id(result.output)
    brief = Brief.model_validate_json((folder / "brief.json").read_text(encoding="utf-8"))
    assert brief.request.role == "Data Analyst" and brief.evidence_status == "none"  # the fake finds nothing
    assert (folder / "brief.md").read_text(encoding="utf-8").startswith("# Talent market brief")
    plan = HiringPlan.model_validate_json((folder / "hiring_plan.json").read_text(encoding="utf-8"))
    assert plan.must_haves == [] and "No postings for this job were found" in " ".join(plan.caveats)
    assert (
        (folder / "hiring_plan.md")
        .read_text(encoding="utf-8")
        .startswith("# Draft hiring plan: Data Analyst")
    )
    assert "a draft hiring_plan.md" in result.output


def test_request_with_markup_characters_is_printed_safely(use_settings):
    result = runner.invoke(cli.app, ["run", "Engineer [/bold] Texas", "--yes"])
    assert result.exit_code == 0, result.output
    assert "[/bold]" in result.output


@pytest.mark.parametrize("args", [["run", "   "], ["run", "x", "--seniority", "wizard"]])
def test_bad_input_is_a_usage_error(use_settings, args):
    assert runner.invoke(cli.app, args).exit_code == 2


def test_resume_unknown_thread(use_settings):
    result = runner.invoke(cli.app, ["resume", "nope"])
    assert result.exit_code == 2
    assert "No saved run" in result.output


def test_resume_finished_run(use_settings):
    thread = _thread_id(runner.invoke(cli.app, ["run", "x", "--yes"]).output)
    result = runner.invoke(cli.app, ["resume", thread])
    assert result.exit_code == 0
    assert "already finished" in result.output


def test_resume_continues_a_crashed_run(use_settings, monkeypatch):
    calls: list[int] = []

    def crash_once(state):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("simulated crash")
        return {}

    monkeypatch.setitem(graph_module.NODES, "aggregate_market", crash_once)
    first = runner.invoke(cli.app, ["run", "x", "--yes"])
    assert first.exit_code == 1
    assert "simulated crash" in first.output  # one friendly line, not a traceback
    second = runner.invoke(cli.app, ["resume", _thread_id(first.output)])
    assert second.exit_code == 0, second.output
    assert "Continuing an interrupted run" in second.output
    assert len(calls) == 2


def test_unexpected_errors_print_one_redacted_line(settings, monkeypatch):
    secret = "fakeadzunakey0123456789abcdef"
    with_secret = settings.model_copy(update={"adzuna_app_key": SecretStr(secret)})
    monkeypatch.setattr(cli, "load_settings", lambda **_: with_secret)

    def boom(*args, **kwargs):
        raise RuntimeError(f"401 Client Error for url: https://api.adzuna.com/x?app_key={secret}")

    monkeypatch.setattr(cli, "build_graph", boom)
    result = runner.invoke(cli.app, ["run", "x", "--yes"])
    assert result.exit_code == 1
    assert secret not in result.output
    assert "app_key=***" in result.output


def test_ctrl_c_exits_with_130(use_settings, monkeypatch):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "build_graph", interrupted)
    result = runner.invoke(cli.app, ["run", "x", "--yes"])
    assert result.exit_code == 130


def test_graph_prints_and_writes_mermaid(tmp_path):
    assert "assess_request" in runner.invoke(cli.app, ["graph"]).output
    target = tmp_path / "graph.mmd"
    assert runner.invoke(cli.app, ["graph", "--out", str(target)]).exit_code == 0
    assert "render_brief" in target.read_text(encoding="utf-8")


def _ambiguous_then_clear():
    return fake_bundle(
        fake_model(
            assessment(
                "Engineer",
                "Texas",
                "us",
                scope="region",
                questions=[
                    question(
                        "role", "Which kind of engineer?", ["Software", "Civil", "Mechanical"], "Software"
                    ),
                    question("location", "Where in Texas?", ["Statewide", "Austin", "Dallas"], "Statewide"),
                ],
            ),
            assessment("Software Engineer", "Austin", "us"),
        )
    )


def test_run_pauses_asks_and_resumes_the_same_thread(use_settings, monkeypatch):
    monkeypatch.setattr(cli, "build_llms", lambda _settings: _ambiguous_then_clear())
    # "1" picks the first option; an empty line accepts the default.
    result = runner.invoke(cli.app, ["run", "Engineer, Texas", "--yes"], input="2\n\n")
    assert result.exit_code == 0, result.output
    assert "Which kind of engineer?" in result.output and "Where in Texas?" in result.output
    assert "render_brief" in result.output


def test_resume_shows_the_saved_questions_after_a_restart(use_settings, monkeypatch):
    monkeypatch.setattr(cli, "build_llms", lambda _settings: _ambiguous_then_clear())
    first = runner.invoke(
        cli.app, ["run", "Engineer, Texas", "--yes"], input=""
    )  # no input: Ctrl+D at prompt
    thread = _thread_id(first.output)
    # A second process: the questions come from the checkpoint, the intake LLM is not called again.
    monkeypatch.setattr(
        cli,
        "build_llms",
        lambda _settings: fake_bundle(fake_model(assessment("Software Engineer", "Austin", "us"))),
    )
    second = runner.invoke(cli.app, ["resume", thread], input="1\n3\n")
    assert second.exit_code == 0, second.output
    assert "waiting for your answers" in second.output
    assert "Which kind of engineer?" in second.output
    assert "render_brief" in second.output


def test_out_of_range_number_is_asked_again(use_settings, monkeypatch):
    monkeypatch.setattr(cli, "build_llms", lambda _settings: _ambiguous_then_clear())
    result = runner.invoke(cli.app, ["run", "Engineer, Texas", "--yes"], input="7\n1\n\n")
    assert result.exit_code == 0, result.output
    assert "Please pick 1-3" in result.output


def test_a_run_that_stops_without_a_brief_exits_with_3(use_settings, monkeypatch):
    ireland = assessment("Nurse", "Dublin", "ie")
    monkeypatch.setattr(
        cli, "build_llms", lambda _settings: fake_bundle(fake_model(ireland, ireland, ireland))
    )
    result = runner.invoke(cli.app, ["run", "Nurse, Dublin", "--yes"], input="\n\n")
    assert result.exit_code == 3
    assert "Stopped" in result.output and "not one of the 19 markets" in result.output


def test_an_interrupted_run_says_exactly_how_to_resume(use_settings, monkeypatch):
    monkeypatch.setattr(cli, "build_llms", lambda _settings: _ambiguous_then_clear())
    result = runner.invoke(cli.app, ["run", "Engineer, Texas", "--yes"], input="")  # input closed
    assert result.exit_code == 130
    assert f"scout resume {_thread_id(result.output)}" in result.output


def test_plan_review_enter_approves(use_settings):
    result = runner.invoke(cli.app, ["run", "Data Analyst, Bangalore"], input="\n")  # no --yes
    assert result.exit_code == 0, result.output
    assert "Search plan · review" in result.output
    assert "approved by the user" in result.output


def test_plan_review_edit(use_settings):
    # e = edit; titles; Enter keeps the place; 45 is refused, then 60 is accepted
    result = runner.invoke(
        cli.app, ["run", "Data Analyst, Bangalore"], input="e\nData Analyst, BI Analyst\n\n45\n60\n"
    )
    assert result.exit_code == 0, result.output
    output = " ".join(result.output.split())  # Rich wraps long lines at the runner's 80 columns
    assert "Please type 30, 60 or 90" in output
    assert "titles: Data Analyst, BI Analyst" in output and "window: last 60 days" in output


def test_plan_review_only_enter_or_yes_approves(use_settings):
    result = runner.invoke(cli.app, ["run", "Data Analyst, Bangalore"], input="n\n\n")  # "n" is asked again
    output = " ".join(result.output.split())
    assert result.exit_code == 0, result.output
    assert "Press Enter to search with this plan, or type e to edit it" in output
    progress = output.split("Talent market brief:")[0]  # the brief's run notes repeat the note
    assert progress.count("approved by the user") == 1


def test_editing_the_place_asks_for_its_scope(use_settings):
    result = runner.invoke(cli.app, ["run", "Data Analyst, Bangalore"], input="e\n\nKarnataka\nregion\n\n")
    assert result.exit_code == 0, result.output
    output = " ".join(result.output.split())
    assert "place: Karnataka; scope: region" in output


def test_resume_answers_a_pending_plan_review_without_planning_again(use_settings, monkeypatch):
    planners = []

    def bundle(_settings):
        planner = default_planner()
        planners.append(planner)
        return fake_bundle(fake_model(assessment()), planner)

    monkeypatch.setattr(cli, "build_llms", bundle)
    first = runner.invoke(cli.app, ["run", "Data Analyst, Bangalore"], input="")  # input closed at the review
    assert first.exit_code == 130
    second = runner.invoke(cli.app, ["resume", _thread_id(first.output)], input="\n")
    assert second.exit_code == 0, second.output
    assert "Search plan · review" in second.output and "approved by the user" in second.output
    assert planners[1].prompts == []  # the plan came from the checkpoint


def test_overlong_request_is_a_usage_error(use_settings):
    assert runner.invoke(cli.app, ["run", "x" * 501]).exit_code == 2


def test_doctor_reports_missing_keys_without_crashing(use_settings):
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert "GEMINI_API_KEY" in result.output
    assert "problem" in result.output


def test_doctor_shows_the_job_source_calls_and_recordings(use_settings):
    result = runner.invoke(cli.app, ["doctor"])
    assert "Jobs source" in result.output and "offline" in result.output
    assert "0 in total, 0 today" in result.output
    assert "offline recordings (none found)" in result.output
    assert "350 (18 LLM batches)" in result.output


def test_each_search_and_each_broadening_step_is_shown(use_settings):
    result = runner.invoke(
        cli.app, ["run", "Data Analyst, Bangalore", "--yes"]
    )  # no recordings: nothing found
    assert result.exit_code == 0, result.output
    text = " ".join(result.output.split())  # Rich wraps long lines
    assert "Bangalore (city), last 30 days: 0 postings not seen before" in text
    assert "Only 0 postings matched the job titles (need 30): searched the last 60 days" in text
    assert "searched all of India (its region is not known)" in text
    assert "India (country), last 60 days" in text


def test_the_analysis_is_summarised(use_settings, monkeypatch):
    from scout.models import Posting
    from tests.fakes import FakeSource

    ads = [Posting(id=f"p{i}", title="Data Analyst", company=f"Co {i}", description="SQL") for i in range(35)]
    monkeypatch.setattr(cli, "make_job_source", lambda _settings: FakeSource(ads))
    result = runner.invoke(cli.app, ["run", "Data Analyst, Bangalore", "--yes"])
    assert result.exit_code == 0, result.output
    text = " ".join(result.output.split())
    assert "Read 35 of 35 postings: 35 the same job, 35 at the requested level" in text
    assert "Read batch 1 of 2: 20 postings, 20 the same job (ReadingFakeChatModel)" in text
    assert "Read batch 2 of 2: 15 postings" in text
    assert "Salary: 0 employer-disclosed figures, too few for a band" in text


# --- scout evidence (Phase 12) ---------------------------------------------------------------
def _postings():
    from scout.models import Posting

    ads = [
        Posting(
            id=f"a{i:02d}",
            title="Data Analyst" if i % 5 else "Data Entry Operator Analyst",
            company=f"Co {i}",
            location="Bangalore, Karnataka",
            salary_min=900_000 if i < 4 else None,
            salary_is_predicted=i >= 4,
            url=f"https://www.adzuna.in/details/{i}",
        )
        for i in range(35)
    ]
    return ads


def _finished_run(monkeypatch):
    from tests.fakes import FakeSource, reading_model

    def judge(posting_id, text):
        return {"same_job": "Entry Operator" not in text}

    monkeypatch.setattr(cli, "make_job_source", lambda _settings: FakeSource(_postings()))
    monkeypatch.setattr(
        cli, "build_llms", lambda _settings: fake_bundle(fake_model(assessment()), None, reading_model(judge))
    )
    result = runner.invoke(cli.app, ["run", "Data Analyst, Bangalore", "--yes"])
    assert result.exit_code == 0, result.output
    return _thread_id(result.output)


def test_evidence_lists_the_postings_behind_a_finding(use_settings, monkeypatch):
    thread = _finished_run(monkeypatch)
    pay = runner.invoke(cli.app, ["evidence", thread, "pay"], env={"COLUMNS": "200"})
    assert pay.exit_code == 0, pay.output
    text = " ".join(pay.output.split())
    assert "the full range of 3 salaries" in text  # a01-a03 (a00 is another job)
    assert text.count("adzuna.in/details/") == 3 and "adzuna.in/details/1 " in text
    everything = runner.invoke(cli.app, ["evidence", thread], env={"COLUMNS": "200"})
    assert "The 28 evidence postings" in everything.output and "E28" in everything.output


def test_evidence_explains_what_was_left_out(use_settings, monkeypatch):
    thread = _finished_run(monkeypatch)
    result = runner.invoke(cli.app, ["evidence", thread, "--rejected"], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    assert "7 postings collected but left out of the evidence" in result.output
    assert result.output.count("not the requested job") == 7


def test_evidence_rejects_an_unknown_finding_or_thread(use_settings, monkeypatch):
    thread = _finished_run(monkeypatch)
    unknown = runner.invoke(cli.app, ["evidence", thread, "salary"])
    assert unknown.exit_code == 2 and "unknown finding 'salary'" in " ".join(unknown.output.split())
    missing = runner.invoke(cli.app, ["evidence", "000000000000"])
    assert missing.exit_code != 0 and "No saved run" in missing.output


def test_no_llm_key_stops_before_the_run_with_a_clear_message(settings, monkeypatch):
    monkeypatch.setattr(cli, "load_settings", lambda **_: settings)  # no keys at all, real build_llms
    result = runner.invoke(cli.app, ["run", "Data Analyst, Bangalore", "--yes"])
    assert result.exit_code == 2
    assert "No LLM key configured. Set GEMINI_API_KEY and/or GROQ_API_KEY in .env." in result.output


# --- scout web ----------------------------------------------------------------------------------
def test_web_starts_streamlit_on_localhost_only(use_settings, monkeypatch):
    calls = []
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(cli.subprocess, "call", lambda command: calls.append(command) or 0)
    result = runner.invoke(cli.app, ["web", "--port", "8600"])
    assert result.exit_code == 0
    command = calls[0]
    assert command[1:4] == ["-m", "streamlit", "run"] and command[4].endswith("web.py")
    assert command[command.index("--server.address") + 1] == "localhost"
    assert command[command.index("--server.port") + 1] == "8600"
    assert command[command.index("--server.fileWatcherType") + 1] == "none"  # no stale classes mid-run


def test_web_without_streamlit_says_how_to_install_it(use_settings, monkeypatch):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    result = runner.invoke(cli.app, ["web"])
    assert result.exit_code == 2 and 'pip install -c constraints.txt -e ".[ui]"' in result.output


def test_prefs_shows_what_a_run_taught_the_store_and_forget_clears_it(use_settings):
    assert "Nothing remembered yet" in runner.invoke(cli.app, ["prefs"]).output
    result = runner.invoke(cli.app, ["run", "Data Analyst, Bangalore", "--yes", "--currency", "USD"])
    assert result.exit_code == 0, result.output
    assert "Remembered for your next runs: country India, currency USD" in result.output
    shown = runner.invoke(cli.app, ["prefs"]).output
    assert "currency: USD (from run" in shown and "country: India (from run" in shown
    assert "currency: USD" in runner.invoke(cli.app, ["doctor"]).output
    assert "Forgot 2 preferences." in runner.invoke(cli.app, ["prefs", "--forget"]).output
    assert "Nothing remembered yet" in runner.invoke(cli.app, ["prefs"]).output
