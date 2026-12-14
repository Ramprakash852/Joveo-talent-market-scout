# Talent Market Scout

A human-in-the-loop AI agent, built with **LangGraph** and **LangChain**, that turns a hiring request
("Data Analyst, Bangalore") into a short, evidence-backed talent market brief: how many jobs are open,
what they pay, which skills employers ask for, and how hard the role will be to hire.

> **Status: Phase 14 of 15.** The agent is complete: intake and the clarification pause, search planning
> and its review pause, the job search (live Adzuna API or offline recordings), broadening, batched
> analysis, the structured brief with its evidence trail, and failure handling
> ([docs/FAILURES.md](docs/FAILURES.md)). **Two real sample runs are in [samples/](samples/).** Still to
> come: the write-up. See [docs/DECISIONS.md](docs/DECISIONS.md) for the design decisions.

## Setup

Requires **Python 3.12**. Install in editable mode (`-e`): the app finds `.env`, `.cache/` and `runs/`
relative to the repository.

```bash
python -m venv .venv
.venv\Scripts\activate                          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -c constraints.txt -e ".[dev]"      # constraints.txt = the exact versions this was verified on
```

`uv` also works: `uv venv && uv pip install -c constraints.txt -e ".[dev]"`.

Optional but recommended, a local guard that blocks commits containing secrets
(the first run downloads and builds gitleaks, so it is slow):

```bash
pre-commit install
```

Then create your configuration and fill in the keys (all have free tiers):

```bash
cp .env.example .env               # Windows: Copy-Item .env.example .env
```

| Variable | Where to get it | Needed for |
|---|---|---|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | [developer.adzuna.com](https://developer.adzuna.com) | live job postings |
| `GEMINI_API_KEY` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | primary LLM |
| `GROQ_API_KEY` | [console.groq.com/keys](https://console.groq.com/keys) | fallback LLM |

Real environment variables with the same names override `.env`.

## Usage

```bash
scout doctor            # check configuration (add --live to make one tiny call per LLM)
scout graph             # print the agent graph as Mermaid
scout run "Data Analyst, Bangalore" --yes
scout resume <thread>   # continue a paused or interrupted run from its checkpoint
scout evidence <thread> # the postings behind a finished run's findings
```

**When the request is ambiguous** ("Engineer, Texas"), the run pauses and asks at most one question
about the role and one about the location, each with numbered options and a default. Type a number,
your own words, or press Enter for the default ("not sure" also means "use the default"). At most two
rounds are asked; after that the defaults apply and are listed as assumptions. You can close the
terminal at a question and continue later with `scout resume <thread>`: the questions are read back
from the checkpoint, not regenerated.

**Before searching**, the run shows its search plan (job titles, place, date window, target number of
postings) and waits: press Enter to search, or `e` to edit the titles, the place or the window (30, 60
or 90 days). `--yes` skips this review. The plan comes from the model's call to the `search_jobs` tool,
whose arguments are just the titles and the place. Python checks them first: the requested role first,
no other seniority levels or broader titles, no titles that would only repeat results, at most 3 titles,
and the place you asked for.

Exit codes: `0` brief produced, `1` error, `2` usage or configuration, `3` stopped without a brief
(e.g. a country the job data does not cover), `130` interrupted. After any stop, the run can be resumed.

**Searching again.** The same ad posted twice (same title, company and place, near-identical text)
counts once. If fewer than 30 distinct postings match the job titles, the agent searches again, at
most twice: first further back (60 days, same place), then a wider place (a city's region, read from
the postings found, or the whole country). Every step is shown and written to the run notes, e.g.
*Only 4 postings matched the job titles (need 30): widened the area from Austin to Texas*.

**Reading the postings.** An LLM reads every distinct posting, 20 per call, and answers a few
questions about its text: is it the requested job (at any level)? which level? which skills does
it name? Python then computes every number from those answers: how many postings are the same job,
the most common titles, the skills (only those actually written in the ads, with how many ads name
any), a salary band from employer-disclosed salaries only, and demand signals for the outlook.

**Large runs.** A run collects at most 350 postings (`scout doctor` shows the limit), read in batches
of 20, two at a time, with one progress line per batch. If the LLM provider reports a rate limit or
its free daily quota, the run stops and says so; `scout resume <id>` later reads only the batches not
yet read (the free Gemini quota resets at midnight Pacific).

**The brief.** Python first decides everything the brief may say: a list of facts (demand, top
employers, how recent, pay, skills, seniority, titles), each with its numbers, the postings behind it
and a confidence tag, plus the hiring-outlook label and the job titles that may be recommended. The LLM
then picks the 3-6 facts that matter most and writes the summary, the insights and the one-line outlook
reason, writing every number as a placeholder such as `{evidence}` that Python fills in. Python checks
the draft (no digits or number words, only known placeholders, a title from the options); a rejected
draft goes back to the LLM once with the reasons, and if it still fails, or no model answers, the brief
uses Python's own wording of the same facts. Every run ends with a complete brief, saved as
`runs/<thread>/brief.json` and `brief.md`.

- **Confidence** (on every insight): high from 30 postings, medium from 10, low below; one level lower
  when the finding covers under half of the postings (pay, skills, seniority usually do), includes a
  wider area, or 20% or more of the postings could not be read.
- **Hiring outlook**, by a fixed rule on demand in the requested place: fewer than 10 employers posting
  in the last 30 days is *Favourable*, 10-74 *Competitive*, 75 or more *Hard to fill*; one employer with
  half the postings makes it one step easier; a senior or lead hire, or 40% or more of the postings in
  the last 7 days, each make it one step harder. Postings show demand, not candidates, so the outlook's
  confidence is never above medium.
- **Thin evidence** (under 30 postings for the job) puts a Python-written warning at the top; with no
  postings at all, the LLM is not called.

**The evidence behind every figure.** The brief ends with an appendix listing the postings it
rests on (E1, E2, ... newest first: title, employer, place, date, disclosed pay and a link to the ad on
Adzuna), and each insight cites its postings. Before the brief is saved, an audit recomputes every
figure from the postings its ids point to and prints the result ("Audit: 104 figures recomputed from
the postings behind them: all match"); a mismatch would be listed, never hidden. To look at the
postings behind a finding of a finished run (no LLM or API calls):

```bash
scout evidence <thread>              # every evidence posting
scout evidence <thread> pay          # the postings behind one finding (demand, pay, skills, ...)
scout evidence <thread> --rejected   # the postings left out, and why
```

The brief writer was evaluated live on six markets, sentence by sentence; what it got wrong and what
changed is in [docs/evals/brief.md](docs/evals/brief.md).

**When things go wrong.** A run never crashes: it ends with a brief that says what went wrong, or stops
where `scout resume` can continue. Python's banner at the top of the brief says why evidence is missing
or weak (the job search failed or stopped early, too few postings, postings the LLM could not read, a
widened place). Salaries that look hourly, monthly or mistyped are left out and counted; a requested
currency other than the market's is named, not converted; a lead skill must be named by two employers.
Every failure point, what you see and the test that proves it: [docs/FAILURES.md](docs/FAILURES.md).

**Samples.** [samples/](samples/) holds two live runs: "Data Analyst, Bangalore" (clear, straight through)
and "Engineer, Texas" (two clarifying questions, then the plan review), each with `brief.json`, `brief.md`,
the questions asked and the console transcript. `scripts/save_sample.py` saves a finished run there;
`scripts/replay_from.py <thread> <node>` re-runs a finished run from an earlier step with the current code
(LangGraph checkpoint time travel), replaying its recorded job pages instead of paying for them again.

**Job data.** `JOBS_SOURCE=adzuna` searches the live Adzuna API: up to 50 postings per page, newest
first, until the plan's target is reached, with at most 8 calls per run (`ADZUNA_MAX_CALLS_PER_RUN`) and
2.5 seconds between calls. Every live response is saved, with tracking tokens removed, to the git-ignored
`.cache/recordings/`. `JOBS_SOURCE=offline` searches those recordings instead, with the same title and
place rules, so development uses no API quota. `scout doctor` shows how many Adzuna calls this machine
has made (Adzuna does not report what is left) and how recent the recordings are. If the API fails, the
run keeps what it already fetched; a rejected key, a used-up quota or an outage stops further searching.
A resumed run reuses the pages it already fetched instead of paying for them again, and its call budget
carries over.

Optional tracing: set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` to send traces to
[LangSmith](https://smith.langchain.com) (free Developer plan). Traces include prompts and postings.

## Tests

```bash
pytest          # offline: fake LLMs, no keys, no network; your shell's keys are hidden from tests
ruff check .
python evals/intake_eval.py   # live: checks the intake prompt on the real model (~25 free calls)
python evals/plan_eval.py     # live: checks the planner on 12 requests (12 free calls)
```

Latest evaluations on the real model: [intake](docs/evals/intake.md) (14/14 first-round decisions,
5/5 pause-and-resume conversations) and [planner](docs/evals/plan.md) (10/12 raw tool calls needed no
correction at all; the guardrails removed redundant titles in the other two).

## Data and terms

Job and salary data: [The Adzuna API](https://www.adzuna.co.uk/). This is a non-commercial evaluation
project using Adzuna's free tier; commercial use would need a licence from Adzuna. Free-tier Gemini
requests may be used by Google to improve its products, so do not send confidential data.
