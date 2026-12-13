# Engineering decision log

Each entry: what we chose, what else we considered, why, and what we gave up.
Phases refer to the build plan (0 = understanding, 15 = README and write-up).

## Guiding principle

**The graph decides *when*, the LLM reads and judges, Python counts and guarantees.**
Every routing decision is a conditional edge over typed state. The LLM handles what needs
language understanding (ambiguity, search queries, relevance, skills, prose). Every number in the
brief is computed by Python from real postings.

## Decisions

| # | Decision | Alternatives | Reason | Trade-off |
|---|---|---|---|---|
| D1 | Python 3.12 | TypeScript | Preferred by the assessment; most mature LangGraph | none significant |
| D2 | Adzuna `search` endpoint only | also `histogram`, `top_companies`, `history` | Assessment forbids off-the-shelf salary/market products; every number must trace to postings | We compute what Adzuna would hand us pre-aggregated |
| D3 | LLM reads and judges, Python counts | all-LLM analysis; all-rules analysis | Traceable numbers and a genuine agent | More code than one big prompt |
| D4 | `SqliteSaver` checkpointer | `MemorySaver` | Paused runs survive a process restart; demoable | Needs `check_same_thread=False` and a serializer allow-list |
| D5 | Clarification as a bounded loop (max 2 rounds) | single round | The same mechanism handles a vague request and a vague answer | One more loop to explain |
| D6 | Search tool returns content + artifact | raw JSON to the model | The model sees a one-line summary; full postings stay in state | Less common LangChain feature |
| D7 | Always batch the analysis (20 per batch) | batch only above 200 postings | One code path; real limits are output tokens and per-minute quota | Extra calls on tiny runs |
| D8 | Numbers by Python, prose by the LLM with `{placeholders}` | LLM writes numbers | Invented numbers become impossible by construction | Slightly constrained prose |
| D9 | Provider-agnostic chains with cross-vendor fallback | one hard-wired provider | Free tiers are volatile | Output style varies by provider |
| D10 | Cache-through for API and LLM in development | live calls every time | Quota is the binding limit | Data freshness must be shown in run notes |
| D11 | `title_only` search per title variant; keywords only when broadening | keyword (`what`) search | Measured: keyword search was 28-32% on-title, `title_only` 100% | Fewer matches, so broadening matters more |
| D12 | Only `salary_is_predicted == "0"` counts as disclosed pay | use all salary fields | Measured: 50/50 US salaries for "Engineer, Texas" were Adzuna estimates | Thin salary evidence in some markets |
| D13 | Dedupe by id, then by title+company+location with snippet similarity >= 90 | id only; title only | Measured: re-posts have identical snippets, distinct openings do not | Needs a fuzzy-match library (RapidFuzz) |
| D14 | Spread page sampling for markets larger than the target | first N newest | Measured: newest 50 of 27,321 were 19/50 one employer's burst | Sample, not census: stated in the brief |
| D15 | Strip `utm_source` and `adref` from stored postings | store raw | `redirect_url` embeds the Adzuna app id | none |
| D16 | Pay period from value ranges, not keywords | keyword cues | "monthly" appears in job duties, not only pay | Edge cases need sanity bounds |
| D17 | `JobSource` interface: live Adzuna or offline recordings | live only | The free key allows 25 calls in total | About 80 extra lines |
| D18 | The search plan **is** the model's tool call; review edits that call | separate plan call, then tool call | One LLM call, genuine tool use, natural review step | Less conventional; needs explaining |
| D19 | TypedDict state + Pydantic values + dataclass context | Pydantic state | LangGraph does not validate node writes anyway (verified); context keeps clients out of checkpoints | We validate at boundaries ourselves |
| D20 | Rule-based hiring outlook, LLM writes the one-line reason | LLM picks the label | Same data gives the same label; auditable | Rules are crude without talent-supply data |
| D21 | Models per role: Gemini flash-lite (reason, extract), Gemini 3.8 flash (brief), Groq gpt-oss fallbacks | one model everywhere | Spreads free quota; flash has ~20 requests/day, flash-lite ~500 | Two providers to configure |
| D22 | Our own fallback loop instead of `.with_fallbacks()` | LangChain `with_fallbacks` | `with_fallbacks` re-raises the first error, hiding "bad output" vs "outage". Bad output (a schema mismatch, a missing tool call, or Groq's HTTP 400 `tool_use_failed` / `json_validate_failed`) earns one repair round in which that model sees its rejected answer; models that had an outage are not called again | ~60 lines of our own code |
| D23 | Thresholds copied into state as `RunPolicy` | routers read Settings | Routers stay pure functions of state; resumed runs keep their thresholds | Slight duplication |
| D24 | Walking skeleton first (all nodes as stubs, real routing) | build node by node | End-to-end from day 1; the diagram is final early | Stubs are temporary code |
| D25 | Works with plain pip **and** uv; `constraints.txt` pins the verified versions | uv only, open ranges | Reviewers may not have uv; several code comments describe version-specific behaviour | Constraints must be regenerated when upgrading |
| D26 | Every error the CLI prints is one redacted line; every log record is redacted; `hide_input_in_errors` | trust libraries | `requests` puts the Adzuna key in URLs and error messages (verified); a reviewer reproduced a full key in a raw traceback | Full tracebacks only at `LOG_LEVEL=DEBUG` |
| D27 | Clarification limit enforced in the router as well as the node, and the router never goes to search without a validated request; `recursion_limit=50` | rely on the node alone | Both loops (clarify, broaden) are bounded where the graph decides; a routing bug fails fast | none |
| D28 | Tests hide the developer's environment (keys, LangSmith, overrides) | trust the shell | Real env vars beat `.env`; an exported key would leak into tests and failing diffs | none |
| D29 | LangSmith settings live in Settings and are exported only when tracing is on | rely on `.env` | pydantic-settings never exports `.env` to the environment, which LangSmith reads (verified) | Traces include prompts and postings: off by default |
| D30 | Untrusted text (requests, model output, errors) printed as plain Rich `Text`, never markup | f-strings with markup | `[/x]` in a request crashed the error handler; `[...]` silently vanished | none |

### Phase 5: intake and the human-in-the-loop pause

| # | Decision | Alternatives | Reason | Trade-off |
|---|---|---|---|---|
| D31 | The LLM reads the request and proposes questions; Python validates (role, location, country, currency) and decides what is asked | LLM decides everything; rules only | Ambiguity needs language understanding; validity needs rules. The schema only allows questions about `role` or `location`, so "never ask about salary" is enforced by structure | Two layers to explain |
| D32 | `ask_user` contains only `interrupt()`; questions are written to state before the pause | ask inside the LLM node | LangGraph re-runs the paused node on resume (verified); this way resume never calls the LLM and shows exactly the saved questions, even after a restart | One extra node |
| D33 | A resume schema built per pause (pydantic `create_model`, unknown ids forbidden) | one generic `dict[str, str]` schema | A UI keying answers by "1"/"2" is rejected before LangGraph stores it, and the question stays pending; with a generic schema every answer silently became the default. Verified to survive a restart | A dynamic model is less obvious than a static one |
| D34 | Enter, "skip" or "don't know" means "you choose": the offered default, recorded as such. Other free text goes to the model; Python notes what the final free-text answers led to | let the model interpret everything | Deterministic and predictable. The live eval showed the model silently accepting "not sure" without a follow-up or a note | A fixed list of "don't know" phrases |
| D35 | At most one question per topic; validation questions beat model questions; missing information is asked as free text on purpose | keep every question | The live eval caught "Where is the role based?" and "What is the location?" asked together. Free text for missing info avoids invented options | At most two questions in practice (the assessment allows 1-3) |
| D36 | An LLM outage during intake raises and keeps the checkpoint before the node; only unusable output stops the run with a reason | turn every LLM failure into a stop | A review reproduced users losing their answers to a transient outage. Now `scout resume` retries with the answers intact | A failed run exits non-zero instead of printing a brief |
| D37 | Country from the code, alpha-3 or name; unknown country asks "Which country is X in?"; unsupported market asks for a covered one, then stops | trust the model's code | "IND" or a missing code was reported as "we don't cover India" | A small alias table |
| D38 | Exit codes: 0 brief, 1 error, 2 usage/config, 3 stopped without a brief, 130 interrupted; every stop after the run started prints `scout resume <thread>` | exit 0 unless crashed | Scripts and graders can tell a stopped run from a successful one | none |
| D39 | A live intake evaluation (`evals/intake_eval.py`): exact question topics for 15 labelled requests, plus 5 real pause/resume conversations | unit tests with fake models only | Fakes cannot test prompt quality; the eval found two real bugs (duplicate questions, silent "not sure"). Results in `docs/evals/intake.md` | About 25 free-tier calls per full run (cached afterwards) |

### Phase 6: search planning and the plan-review pause

| # | Decision | Alternatives | Reason | Trade-off |
|---|---|---|---|---|
| D40 | Hybrid plan. The tool's arguments are exactly the model's decision: which job titles, and where. Python owns scope, date window, target number of postings, country and API budget, and the tool reads them from the approved plan in state | LLM plans everything; fixed synonym lists; ask the model for values Python overwrites | Synonyms need language knowledge (the live interview uses roles no list would cover); quota and recency must never be a model's choice; the schema does not pretend the model decides what it doesn't | The tool depends on state as well as its arguments |
| D41 | Guardrails on the model's call. The requested role comes first, exactly as given. Every first-search query matches on the title. Dropped, each with a note: a variant adding a seniority level the role lacks; a variant broader than the role ("Analyst" for "Data Analyst"); a variant containing all the words of an earlier title (titles match when all their words appear in any order, so it only returns a subset: a wasted API call); work modes and non-titles. At most 3 titles. The place is accepted only when it is the requested place written more precisely ("Bangalore, Karnataka", not "Austin, Texas" for "Texas"). Arguments are checked inside the LLM chain, so a malformed call gets one repair round; no usable call falls back to the role title; an outage stays resumable | trust the call; English seniority word list; substring place matching | Mixed-level or broader searches mix labour markets; each query costs scarce API calls; a review reproduced "Texas" silently narrowed to Austin. The live eval caught the level rule dropping "Resident Doctor", the UK's current name for "Junior Doctor" | Rules can still miss a title that names a different job ("Platform Engineer"): shown in the eval for human judgement |
| D42 | `search_jobs` is a module-level `@tool` reading the job source from the run context and the rest from state through `ToolRuntime`, which the model never sees (verified) | pass them as model arguments; build the tool per run | The model cannot choose the market or the data source, and the graph's ToolNode is built once | Tool code depends on LangGraph's runtime object |
| D43 | Python writes the tool call that will execute, from the validated plan, with one message id per search attempt (an explicit argument, no default) | execute the model's raw message | The ToolNode runs exactly what was validated and approved; a review edit replaces the attempt's call (verified); a broadened search gets a new id so earlier calls and their results stay intact | The model's raw call is kept only in notes and the eval |
| D44 | Plan-review pause (on by default, `--yes` skips it). It shows titles, place and scope, window and target. Enter or "y" approves; "e" edits titles, place (then scope) and window (30/60/90 days); anything else asks again | no review; any key approves | The good-to-have second pause. A review found that "n" approved the plan and logged "approved by the user" | One more pause in interactive runs |
| D45 | Planning has its own LLM role (`plan`), sharing the intake models | reuse the `reason` role | Tests script intake and planning separately; logs say which step called the model | none |
| D46 | Live planner evaluation (`evals/plan_eval.py`), 12 requests (4 not hinted at by the prompt). A case is clean only if the guardrails changed nothing at all, silent changes included | score only noted corrections | **10/12** clean (`docs/evals/plan.md`); the other two are redundant variants the guardrail removed. An earlier, laxer version scored 8/8 and hid this; the strict version first scored 7/12 and found the "Junior Doctor" bugs | Small sample |
| D47 | Phase 7 to-dos from the Phase 6 review: the ToolNode must skip tool calls that already have a result (it re-runs the latest call on every visit, which would triple Adzuna calls in the broaden loop), and use `handle_tool_errors=False` (our own arguments failing is a bug, not something to show the model) | fix later | Found by running a ToolNode in the current graph | none |
