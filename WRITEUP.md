# Talent Market Scout: design write-up

Talent Market Scout turns a hiring request such as "Data Analyst, Bangalore" into an evidence-backed
market brief: open jobs, pay, skills and a hiring outlook. Setup is in the [README](README.md); the key
design decisions are in [docs/DECISIONS.md](docs/DECISIONS.md).

## Architecture

<img src="docs/graph.png" align="right" width="250" alt="The agent graph: 14 nodes from assess_request
to remember_preferences; dashed arrows are the graph's decisions, solid arrows always run">

A LangGraph `StateGraph` of 14 nodes (right: dashed arrows are decisions), built on one rule: **the graph decides when, the LLM reads and
judges, Python counts.**
- **The LLM** does what needs language: reading the request, choosing title variants through a bound
  `search_jobs` tool, reading each posting, writing the prose.
- **Python** does what must be reproducible: validation, routing, every figure and the outlook label.
  Each brief carries an audit that recomputes every number from the postings it cites.

**Routing** lives in five conditional edges, each a pure function of state:
- Is the request clear? Ask, or plan.
- Should the plan be reviewed? Pause, or fetch.
- Enough relevant postings? Broaden (at most twice), or read.
- Any evidence? The LLM writes the brief, or a template does.
- Is the draft valid? Retry once, or render.

**Reading at scale** is a map-reduce: the `Send` API fans out batches of 20 postings, two at a time,
and Python merges the readings, so 20 postings and 350 take the same path. **State** is a `TypedDict`
of Pydantic models, validated at node boundaries (LangGraph does not validate node writes). Clients
and keys live in a runtime context that is never checkpointed.

**The brief is built from Pydantic models in three steps:**
1. Python frames the facts, each with a confidence tag and its posting count.
2. The LLM writes the prose as structured output, with every number as a placeholder.
3. Python checks the draft, fills in the numbers, and renders JSON and Markdown.

The LLM never types a figure, so it cannot invent one. A draft with an unknown placeholder or a
misused count gets one retry before a template takes over.

## Human-in-the-loop

- **The clarifying pause.** `assess_request` saves one to three questions to state; `ask_user`
  contains only `interrupt()`. LangGraph re-runs a paused node from its start; with nothing else
  in that node, a resume never regenerates the questions or calls the LLM again. Answers return
  through `Command(resume=...)`, validated against a schema built for that pause. "Not sure" takes
  the offered default, recorded as an assumption; at most two rounds are asked.
- **The plan-review pause.** Before any paid call, the user approves or edits the titles, place and
  date window. Both pauses work in the terminal and in a local Streamlit UI driving the same graph.
- **Memory across runs.** A LangGraph Store remembers the user's currency, work mode and usual
  country. It is read once at intake, fills only what a request leaves open, and is always disclosed.
- **Resuming.** `SqliteSaver` checkpoints every step, so a closed terminal, Ctrl+C or a crash
  continues with `scout resume`. Nothing is paid for twice: Adzuna pages are replayed from the run's
  recordings, and finished reading batches are kept.

## Failure modes

- **The hiring outlook is the weakest part.** Postings measure demand, never candidate supply, and
  the thresholds were set on one market and checked on a second. A Texas run exposed a sampling
  flaw: the agent read 3 of 26 pages, so 59% of its sample came from the last week, against 44% by
  Adzuna's own count. Pace now uses Adzuna's count, but in a sampled market the employer count is
  still a lower bound. The brief shows the rule's steps and calls it a directional heuristic, not a
  prediction.
- **The prose can confuse two counts**, e.g. "out of 66 listed, 48 are this role" when 48 is out of
  85 read: 2 of 44 sentences in the live evaluation. Python now rejects that pattern, but the check
  tests form, not meaning.
- **Skills are thin because the source data is.** Adzuna returns 500-character snippets, often the
  employer's introduction, so only 11 of 44 relevant Bangalore postings name a skill. Tracing the
  extraction found no skill invented or lost. One employer's boilerplate once made "Artificial
  Intelligence" a lead Data Analyst skill, until lead skills required two employers.
- **Relevance is an LLM judgement:** 84% agreement with a single labeller on 82 postings.
- **Salary periods are inferred from magnitude**, using assumed annual floors per currency.
- **Free-tier models fail.** Fallback models absorbed 503s and 504s, but an exhausted reading quota
  stops the run until it is resumed.
- **Coverage is narrow.** Prompts and thresholds were tuned on two live markets; other edge cases
  rely on offline tests.

The run does not crash: it ends with a brief whose banner states what went wrong (a failed search is
never reported as "no postings"), or stops at a checkpoint it can resume from.
[docs/FAILURES.md](docs/FAILURES.md) maps each failure to its test.

## What's next

- **A supply signal** for the outlook, with thresholds calibrated against recruiters' judgements
  across many markets.
- **Full ad text** from a licensed feed, so skills and seniority come from the whole posting.
- **A sentence-level check** that each sentence agrees with the fact it cites.
- **Larger evaluations** with independent labellers.
- **A hosted version** behind sign-in, so the Store keeps preferences per user.
