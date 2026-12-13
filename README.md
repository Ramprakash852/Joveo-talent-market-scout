# Talent Market Scout

A human-in-the-loop AI agent, built with **LangGraph** and **LangChain**, that turns a hiring request
("Data Analyst, Bangalore") into a short, evidence-backed talent market brief: how many jobs are open,
what they pay, which skills employers ask for, and how hard the role will be to hire.

> **Status: Phase 4 of 15 (foundation).** The full graph is wired as a *walking skeleton*: every node
> and routing decision exists, and node bodies are filled in phase by phase. See
> [docs/DECISIONS.md](docs/DECISIONS.md) for the design decisions and their trade-offs.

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
```

Planned (arrives in Phase 7): `JOBS_SOURCE=offline` replays job-API responses recorded earlier, so
development and tests use no API quota.

Optional tracing: set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` to send traces to
[LangSmith](https://smith.langchain.com) (free Developer plan). Traces include prompts and postings.

## Tests

```bash
pytest          # offline: fake LLMs, no keys, no network; your shell's keys are hidden from tests
ruff check .
```

## Data and terms

Job and salary data: [The Adzuna API](https://www.adzuna.co.uk/). This is a non-commercial evaluation
project using Adzuna's free tier; commercial use would need a licence from Adzuna. Free-tier Gemini
requests may be used by Google to improve its products, so do not send confidential data.
