# Talent Market Scout

A human-in-the-loop AI agent, built with **LangGraph** and **LangChain**. It turns a hiring request such
as "Data Analyst, Bangalore" into a short talent-market brief backed by real job postings: how many jobs
are open, what they pay, which skills employers ask for, and how hard the role will be to hire. If the
request is ambiguous, it asks first. Every number in the brief is computed in Python from postings you
can open; the LLM reads the postings and writes the words.

**See it first:** [two real sample runs](samples/). One is a clear request that goes straight through;
the other is "Engineer, Texas", which pauses to ask two questions.
- **Demo walkthrough (video):** [the graph, the code and the key design decisions, on Loom](https://www.loom.com/share/c5fa0c3077dd425a977e7c00073b5b19)
- Design write-up (architecture, human-in-the-loop, failure modes, what's next): [WRITEUP.md](WRITEUP.md)
- Key design decisions: [docs/DECISIONS.md](docs/DECISIONS.md) (all 96: [docs/decision-log.md](docs/decision-log.md))
- Failure modes and the tests behind them: [docs/FAILURES.md](docs/FAILURES.md)

## Quick start

Requires **Python 3.12**. Install in editable mode (`-e`): the app finds `.env`, `.cache/` and `runs/`
relative to the repository.

```bash
python -m venv .venv
.venv\Scripts\activate                          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -c constraints.txt -e ".[dev]"      # constraints.txt = the exact versions this was verified on
cp .env.example .env                            # Windows: Copy-Item .env.example .env, then fill in the keys
scout doctor                                    # checks the keys and settings (add --live to ping each LLM)
scout run "Data Analyst, Bangalore"
```

`uv` also works: `uv venv && uv pip install -c constraints.txt -e ".[dev]"`. Optionally, `pre-commit
install` adds a gitleaks hook that blocks commits containing secrets. For the local web UI, add the `ui`
extra: `pip install -c constraints.txt -e ".[dev,ui]"`, then `scout web`.

| Variable | Where to get it (all free) | Needed for |
|---|---|---|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | [developer.adzuna.com](https://developer.adzuna.com) | live job postings |
| `GEMINI_API_KEY` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | the primary LLM |
| `GROQ_API_KEY` | [console.groq.com/keys](https://console.groq.com/keys) | the fallback LLM (either LLM key alone works) |

Real environment variables with the same names override `.env`. Every live Adzuna response is saved
(tracking tokens removed) to the git-ignored `.cache/recordings/`. `JOBS_SOURCE=offline` then searches
those recordings instead of the API, so a saved search can be replayed without API calls. The repository ships no Adzuna
data, so offline mode needs a live run first. An offline brief says it is a replay of saved ads, in its
banner and header, and never calls their counts Adzuna's: a role or place never searched live finds only
the saved ads that happen to match.

## Using it

```bash
scout run "Engineer, Texas"            # a new run; --yes skips the plan review
scout resume <thread>                  # continue a paused or interrupted run from its checkpoint
scout evidence <thread> [finding]      # the postings behind a finding (pay, skills, ...); --rejected: left out, and why
scout prefs [--forget]                 # what the agent remembers about you across runs (a LangGraph Store)
scout graph                            # the agent graph as Mermaid text
scout web                              # the same agent in a local web page (needs the ui extra)
```

**The web UI** (`scout web`, Streamlit) is a front end for the same graph and checkpointer, with no agent
logic of its own.

<table>
  <tr>
    <th>1. The request</th>
    <th>2. The clarifying pause</th>
    <th>3. The brief</th>
  </tr>
  <tr>
    <td><a href="docs/web-ui.png"><img src="docs/web-ui.png" width="280" alt="The start page: a hiring
request box with seniority, work mode and currency, and a sidebar to choose offline recordings or the
live Adzuna API"></a></td>
    <td><a href="docs/web-questions.png"><img src="docs/web-questions.png" width="280" alt="The run
paused on 'Engineer, Texas': it needs two details before searching, starting with which type of
engineer"></a></td>
    <td><a href="docs/web-brief.png"><img src="docs/web-brief.png" width="280" alt="A finished brief for
Software Engineer in Texas: 142 relevant postings, at least 66 employers, median pay USD 168,000, with
tabs for the brief, run notes, evidence, hiring plan and JSON"></a></td>
  </tr>
</table>

Click an image to see it full size.

On the page:
- the clarifying questions appear as a form, with the default pre-selected;
- the plan review is a "Check the search before it runs" card: the job titles as chips you can remove
  or add, the place, scope and window, and the most the search can cost (Adzuna calls, or free offline);
- a run's page reads top to bottom, each part with one job:
  1. **Role details**: the request only (role, place, level, work mode, currency, each marked when it
     was remembered or not specified), and where the run is;
  2. **What you decided**: the questions and answers (or that the request was clear), the search and
     who approved it, and any broadening;
  3. **What the agent did**: live or offline, the searches, and the postings at each step (Fetched,
     Unique, Read, Relevant, then the Employers, Salary-covered and Skill-covered among the relevant
     postings, and Listed as a separate count), with each step's log;
  4. **Quick market metrics**: relevant postings, employers, median pay;
  5. tabs: the **brief** (summary, hiring outlook, insights grouped by topic, then the recommendations),
     the **run notes**, the **evidence** table (with links to the ads), a **draft hiring plan** and the
     **JSON**, plus downloads;
- the sidebar chooses the data: offline recordings by default (it lists the searches saved for
  offline), and live Adzuna only after you tick a confirmation;
- a run can be reopened by its thread id, even mid-pause.

It runs on `localhost` only, and the keys never reach the browser. It does not reload code while it runs
(Streamlit's file watcher is off, so a run is served by one version of the code from start to end):
restart `scout web` after updating, then reopen a run by its thread id.

The run pauses at most twice:
- **To clarify an ambiguous request.** "Engineer, Texas" gets one question about the role and one about
  the place, each with numbered options and a default. Type a number, your own words, or press Enter
  for the default.
- **To review the search plan.** It shows the job titles, place, date window and target number of
  postings. Press Enter to search, or `e` to edit.

You can close the terminal at either pause and run `scout resume <thread>` later. The questions are read
back from the checkpoint, not regenerated, and nothing already fetched or read is paid for twice.

The brief prints in the terminal and is saved to `runs/<thread>/brief.json` and `brief.md`, with a draft
`hiring_plan.md` (and `.json`) next to it (see [The hiring plan](#the-hiring-plan-a-draft)). Exit codes:
`0` a brief, `1` an error (resumable), `2` usage or configuration, `3` stopped without a brief (e.g. a
country Adzuna does not cover), `130` interrupted.

## How it works

The graph has 14 nodes and two routing decisions: **request clear?** and **enough postings?**
Dashed arrows are conditional edges, where the graph decides; solid arrows always run.

<p align="center">
  <img src="docs/graph.png" alt="The agent graph: intake and the clarifying pause, planning and the plan
review, fetching with broadening, batched reading, and the brief with its validation retry" width="420">
</p>

<details>
<summary>The same graph as Mermaid, generated from the compiled graph by <code>scout graph</code> (a test
keeps it in step with the code)</summary>

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	assess_request(assess_request)
	ask_user(ask_user)
	plan_search(plan_search)
	review_plan(review_plan)
	fetch_postings(fetch_postings<hr/><small><em>__tools = search_jobs</em></small>)
	collect_postings(collect_postings)
	broaden_search(broaden_search)
	analyse_batch(analyse_batch)
	aggregate_market(aggregate_market)
	frame_brief(frame_brief)
	write_brief(write_brief)
	validate_brief(validate_brief)
	render_brief(render_brief)
	remember_preferences(remember_preferences)
	__end__([<p>__end__</p>]):::last
	__start__ --> assess_request;
	aggregate_market --> frame_brief;
	analyse_batch --> aggregate_market;
	ask_user --> assess_request;
	assess_request -.-> __end__;
	assess_request -.-> ask_user;
	assess_request -.-> plan_search;
	broaden_search --> fetch_postings;
	collect_postings -.-> aggregate_market;
	collect_postings -.-> analyse_batch;
	collect_postings -.-> broaden_search;
	fetch_postings --> collect_postings;
	frame_brief -.-> render_brief;
	frame_brief -.-> write_brief;
	plan_search -.-> fetch_postings;
	plan_search -.-> review_plan;
	render_brief --> remember_preferences;
	review_plan --> fetch_postings;
	validate_brief -.-> render_brief;
	validate_brief -.-> write_brief;
	write_brief --> validate_brief;
	remember_preferences --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

</details>

**One rule throughout: the graph decides when, the LLM reads and judges, Python counts.**

1. **Intake.** `assess_request` (LLM, structured output) reads the request. Python validates role,
   place, country and currency, and decides what to ask. `ask_user` contains only `interrupt()`; answers
   come back through `Command(resume=...)` and are re-assessed, at most 2 rounds.
2. **Search.** `plan_search` is the model's own call to the `search_jobs` tool (a LangChain `@tool`
   bound to the model). Python then guards it: the requested role first, no other levels, at most 3
   titles. `review_plan` is the second pause. `fetch_postings` runs the approved call against Adzuna's
   search endpoint, newest first, spreading pages across large markets. `collect_postings` removes
   reposts and counts postings matching the titles.
3. **Broaden.** Under 30 matching postings, `broaden_search` looks further back (60 days), then wider
   (the city's region, then the country), at most twice. After that, it continues and says so.
4. **Read.** Postings are batched, 20 per LLM call and 2 in parallel, with LangGraph's `Send` API. For
   each posting the LLM answers: the same job? which level? which skills are written in it? A run reads
   at most 350 postings (18 batches; `scout doctor` shows the limit).
5. **Count.** `aggregate_market` is pure Python, and every figure keeps the ids of its postings:
   - the evidence set: the same job at a fitting level;
   - top employers and titles;
   - skills named by at least two employers;
   - a salary band from employer-disclosed salaries only, with hourly, monthly and mistyped figures
     left out and counted;
   - how recent the postings are.
6. **Brief.**
   - `frame_brief` (Python) builds the facts with their confidence and fixes the hiring-outlook label.
   - `write_brief` (LLM, a Pydantic `BriefDraft`) picks 3–6 facts and writes the words, every number as a
     `{placeholder}`.
   - `validate_brief` (Python) rejects digits, number words, claims about candidates, and missing
     required facts, then sends the draft back once with the problems.
   - `render_brief` fills in Python's numbers, audits every figure against its postings, and writes the
     JSON and Markdown.
   - If the LLM cannot write a valid draft, Python's own wording of the same facts is used.
7. **Remember.** `remember_preferences` writes long-term memory, a LangGraph **Store**: the market of a
   finished run, and any currency or work mode the user chose (`--currency`, `--work-mode` or the web
   form). Never a default, never the LLM's reading of the request. The next run's `assess_request` reads
   it once and keeps it in state, so a resumed run makes the same choices. A remembered value is used only
   where the request does not say. The run notes always say so ("Currency: USD, remembered from your
   earlier runs"), and the usual country goes to the intake LLM as a hint, so "Cambridge" need not be
   asked about. `scout prefs --forget` or the web sidebar clears it.

**Currencies.** Salaries always stay as the employers wrote them. When the user's currency is another
one, the salary band is also shown in it, at the European Central Bank's reference rates of one day,
fixed in code with their date ([src/scout/analysis/fx.py](src/scout/analysis/fx.py)). That means no new
API and the same figure on every run. The audit recomputes the conversion.

**State** is a `TypedDict` with Pydantic values ([src/scout/state.py](src/scout/state.py)); list
fields that branches add to (questions and answers, readings, search attempts) use `operator.add`
reducers. Per-run dependencies (settings, LLM clients, the job source) travel in a context object that is
never checkpointed. The checkpointer is `SqliteSaver`, so a paused run survives a restart. It remembers
one run; the Store (`SqliteStore`, its own file) remembers the user across runs.

**Models**, all on free tiers:

| Role | Models, in order |
|---|---|
| Intake and planning | Gemini flash-lite, then Groq gpt-oss-120b |
| Reading postings | flash-lite, then gpt-oss-20b, paced by tokens. A rate limit or quota stops the run, resumable |
| The brief | flash-lite, then gpt-oss-120b, then Gemini 3.8 flash (slow with structured output: last) |

A model that answers badly gets one repair round with its rejected answer.

## The brief

- In this order: a **summary**; the **hiring outlook** (base outlook, recent-activity signal, adjustments,
  final label and confidence);
  the **insights**, grouped under Demand & volume, Compensation, Skills, Seniority and Work mode (only
  the groups with a finding), each keeping its number, confidence, posting count and evidence;
  **recommendations** (job title, salary band, skills to prioritise), marked as suggestions rather than
  market facts; and **run notes** (live or offline, questions and answers, every search and any
  broadening, the postings funnel, assumptions, limitations, the audit).
- **One name per count of postings**, the same in the summary, insights, recommendations, run notes and
  the web page's figures:
  - *Fetched*: returned by the searches; *Unique*: after removing duplicates and reposts; *Read*: the
    unique postings the LLM read;
  - *Relevant* (the evidence): postings read that are this job at the requested level. Every figure in
    the brief is about them, and the summary must give their number;
  - *Employers*, *Salary-covered* and *Skill-covered*: distinct employers among, and postings that
    disclose a salary or name a skill among, the relevant postings;
  - *Listed*: ads with the title for the first search, counted before duplicates were removed or any
    was read. It is a separate count, not a total the others are part of, so a summary sized by it, or a
    sentence that puts it next to another count ("65 ads, of which 45 are relevant"), is sent back to
    the LLM.
- **Thin salary evidence is flagged.** When the pay finding has low confidence, a line above it says to
  read the pay figures as directional, not as the market rate.
- **Confidence** on every insight: high from 30 postings, medium from 10, low below. It is one level lower
  when a finding covers under half of the postings, includes a wider area, or 20% or more could not be
  read.
- **Hiring outlook**, by a fixed rule on demand in the requested place:
  - fewer than 10 employers posting in the last 30 days: *Favourable*; 10–74: *Competitive*; 75 or more:
    *Hard to fill*;
  - one employer with half the postings: one step easier;
  - a senior or lead hire, or 40% or more of ads in the last 7 days (steady hiring is about 23%): one
    step harder each (the rule reads high recent activity as more employers competing; it does not show
    that hiring is harder);
  - never above medium confidence: postings show demand, not candidates.

  The brief shows the base outlook with its range, the recent-activity signal (or why it was not used),
  each adjustment (or that none applied, or that the label was already at the end of the scale), the one
  final label and its confidence. It ends with: "This is a directional MVP heuristic based on configured
  thresholds, not a validated labor-market prediction model." The thresholds are constants in
  `analysis/framing.py`. The summary and insights may not call the market by another label's word.
- **A warning banner written by Python** when the evidence is weak or missing:
  - too few postings;
  - a widened place;
  - a sampled market ("we read 150 of the 1,273 ads Adzuna lists"): pace then comes from Adzuna's own
    counts;
  - postings the LLM could not read;
  - a job search that failed or stopped early, never reported as "no postings".
- **The evidence trail.** Insights cite their postings (E1, E2, ...); an appendix lists them with links
  to the ads; an audit line reports every figure recomputed from its postings.

## The hiring plan (a draft)

The brief answers "what does this market look like"; a recruiter's next step is setting up the role.
`hiring_plan.md` rearranges the brief's own figures into that step, in Python with no LLM, so it adds no
number the audit has not checked:
- the title, the titles employers use, the place, work mode and pay;
- a screening bar: **must-haves** are the brief's lead skills (named by two or more employers, at most
  four); **nice-to-haves** are the other skills, those named by the most employers first, each with its
  posting and employer counts and E-numbers;
- the level mix where postings state one;
- what the outlook label means for the plan (for example, for *Hard to fill*: budget above the median,
  with how many salaries that median rests on).

It carries the brief's banner and says it is a draft to check and edit. It is built from a finished
brief, not by a graph node, so any saved run gets one and it cannot disagree with its brief (D94).

## Known limitations

- **The outlook sees demand, not supply.** Postings show employers hiring, never how many candidates
  there are. The thresholds were set on one market (Bangalore) and checked on a second (Texas). In a
  sampled market the employer count is a lower bound.
- **Snippets only.** Adzuna returns about 500 characters per ad, often the employer's introduction, and
  full ads cannot be fetched without scraping. Skills are therefore thin: in the Bangalore sample, 11 of
  44 relevant postings name one. This is the data, not the extraction: in a replay of 45 relevant postings, every
  snippet was at most 500 characters, 36 were the employer's introduction with no skill in it, and the
  grounding check removed no skill the LLM gave (D96). Broad areas (Data Analytics, Business
  Intelligence, AI) are counted but marked apart from concrete skills such as SQL or Power BI.
- **The LLM's words can still mix up two counts.** For example "out of 66 listed, 48 are this role",
  when 48 is out of the 85 read (2 of 44 sentences in the [live evaluation](docs/evals/brief.md)).
  Python now sends back that pattern (the listed count in a sentence with another count) and a summary
  without the relevant count, but it checks form, not meaning; every figure is shown with its basis and
  postings.
- **Relevance is an LLM judgement.** It agreed with one labeller on 84% of 82 postings
  ([evaluation](docs/evals/reading.md)).
- **Salary periods are inferred from magnitude** (per-currency annual floors are assumptions). A
  converted band uses rates of one fixed day (2026-12-11), so it drifts as rates move.
- **Free tiers are slow and sometimes unavailable.** Runs saw HTTP 503 and 504 errors, absorbed by the
  fallbacks. A reading quota stops the run until it resets; `scout resume` continues.
- **Tested live on two markets only:** Adzuna's free tier limits calls. Everything else runs on 638
  offline tests and recorded data.
- **Not built:** a deployment (a public page would spend the API keys' quota). The web UI is local only,
  and the Store keeps one user per machine; a deployment would key it by the signed-in user.

## Tests and evaluations

```bash
pytest          # 638 tests, offline: fake LLMs and job sources, no keys, no network
ruff check .
python evals/intake_eval.py   # live, on the real model: the intake pause (~25 free calls)
python evals/plan_eval.py     # live: the planner's tool calls on 12 requests
python evals/brief_eval.py    # live: the brief's words on 6 framed markets
```

Live results:

| Evaluation | Result |
|---|---|
| [Intake](docs/evals/intake.md) | 14/14 first-round decisions; 5/5 pause-and-resume conversations |
| [Planner](docs/evals/plan.md) | 10/12 raw tool calls needed no correction |
| [Reading](docs/evals/reading.md) | 84% agreement on relevance |
| [Brief](docs/evals/brief.md) | After the fixes it prompted: 1 of 44 sentences went beyond the facts, and 3 were wrong |

## Project layout

```
src/scout/
  graph.py, state.py, routing.py   the StateGraph, its typed state, every routing decision
  nodes/                           clarify, search, analyse, brief, remember: the node functions
  memory.py                        long-term memory: preferences in a LangGraph Store
  tools.py                         search_jobs, the @tool the planner calls
  sources/                         Adzuna (live, with recording) and offline replay
  analysis/                        reposts, market numbers, the brief's facts and outlook rule, fx rates
  llm.py, prompts.py               model chains with fallbacks, every prompt
  report.py, evidence.py           the brief's checks and rendering; the appendix and the audit
  hiring_plan.py                   a draft hiring plan from a finished brief (no LLM, no new figure)
  progress.py                      what each step decided, as lines: shared by the CLI and the web UI
  cli.py                           scout run / resume / evidence / prefs / graph / web / doctor
  web.py, web_support.py           the local web UI (Streamlit) and its tested form logic
scripts/   save_sample.py (samples/ from a run), replay_from.py (re-run from a checkpoint)
evals/     live evaluations;  docs/  decisions, failure modes, evaluation results
```

## Data and terms

Job and salary data: [Jobs](https://www.adzuna.co.uk/) by Adzuna, through the Adzuna API's search
endpoint only. No scraping, and no Adzuna aggregate or salary products: every figure is computed here
from individual postings. This is a non-commercial evaluation project on Adzuna's free tier; commercial
use would need a licence from Adzuna. Raw Adzuna responses are not redistributed (recordings are
git-ignored). Free-tier Gemini requests may be used by Google to improve its products, so do not send
confidential data. Optional tracing to LangSmith (`LANGSMITH_TRACING=true`) includes prompts and
postings, so it is off by default.
