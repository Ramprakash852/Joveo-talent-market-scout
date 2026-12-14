# Key design decisions

The agent answers the questions every new hiring campaign starts with: how competitive is this role
here, what should we pay, and which skills should the ad lead with. An answer like that is only worth
something if a client can check it, and if it arrives when the APIs behind it misbehave. So every
decision below serves one of three goals: **numbers you can trace**, **a person in control where it
matters**, and **runs that survive real-world failure**.

**Guiding principle: the graph decides *when*, the LLM reads and judges, Python counts.** Every
routing decision is a conditional edge over typed state. The LLM does what needs language: reading an
ambiguous request, choosing search titles, judging each posting, writing prose. Every number is
computed by Python from real postings.

These are the twelve decisions with the most impact. All 96, with their alternatives and trade-offs,
are in the [full decision log](decision-log.md); the `D` numbers below point into it.

---

## Numbers you can trace

### 1. Python counts; the LLM never writes a number (D3, D8, D71)
**Decision.** The LLM reads each posting and answers fixed questions about it (the same job? which
level? which skills are named?). Python computes every figure from those answers. The LLM then writes
the brief's prose with `{placeholders}` where numbers go, and Python fills them. Each insight's
confidence, posting count and posting IDs are copied from Python's facts, never from the model.

**Why.** An LLM summarising a market produces plausible numbers nobody can check. Here an invented
number is impossible by construction, and checking is exact rather than fuzzy ("14.5 lakh" against
1,450,000).

**Cost.** The prose is slightly constrained: no number words like "half".

### 2. Every brief audits itself (D78, D80, D81)
**Decision.** An independent audit recounts each figure from the postings its IDs point to, and
prints the result in the brief: "132 figures recomputed from the postings behind them: all match".
An appendix numbers every evidence posting with a link, and `scout evidence` lists the postings
behind any finding, plus those left out and why.

**Why.** "Every number traces to a real posting" becomes a check that runs on every brief, not a
claim that only tests support. The audit found its own first bug: a wrong figure in one finding was
hidden behind a right one in another.

**Cost.** About 150 lines that re-derive the statistics; a bug in a rule both sides share would pass.

### 3. Raw postings, not pre-aggregated market data (D2, D12, D65)
**Decision.** Only Adzuna's search endpoint is used; pay bands, employer counts and skills are
computed here. A salary counts only when the employer disclosed it, and a skill counts only when it
is written in that posting.

**Why.** Measured: all 50 US salaries for "Engineer, Texas" were Adzuna's own estimates, not
employers' figures. Counting them would have presented a model's guess as market evidence.

**Cost.** Thinner salary and skill evidence in some markets, and the brief says so.

## A person in control where it matters

### 4. A pause that is safe to resume (D32, D33, D27)
**Decision.** `assess_request` writes its questions to state; `ask_user` contains only `interrupt()`.
The resume value is validated by a schema built for those exact questions. Clarification is capped
at two rounds, enforced in the router as well as the node.

**Why.** LangGraph re-runs a paused node from the top on resume. With nothing else in that node, a
resume never repeats an LLM call and shows exactly the saved questions, even after a restart. A
generic answer schema had silently turned mis-keyed answers into defaults; the per-pause schema
rejects them and keeps the question open.

**Cost.** One extra node, and a dynamically built model.

### 5. The search plan is the model's tool call, approved before any paid call (D18, D40, D41, D44)
**Decision.** The planner's `search_jobs` tool call *is* the plan. The model decides only what needs
language: the title variants and the place. Python owns the date window, target, country and API
budget, and drops variants that would waste a call or mix labour markets. A review pause shows the
call to the user, who approves or edits it before any paid request.

**Why.** Synonyms need language knowledge no fixed list covers, but quota and recency must never be a
model's choice. A review caught "Texas" being silently narrowed to Austin; that is now rejected. In
the live planner evaluation, 10 of 12 raw tool calls needed no correction.

**Cost.** The tool reads state as well as its arguments, which takes explaining.

## Runs that survive real-world failure

### 6. Two memories: durable runs, and a user the agent remembers (D4, D53, D52, D93)
**Decision.** `SqliteSaver` checkpoints every step. Every Adzuna page is recorded, scrubbed of
tracking IDs, and replayed on resume. Each run has an 8-call budget, kept on disk so a resume cannot
reset it. A LangGraph Store remembers the user's currency, work mode and usual country. It fills
only what a request leaves open, and it is always disclosed.

**Why.** The checkpointer remembers a run; the Store remembers the user. Reviews found a crash
mid-search that re-ran the whole search (13 calls for one run), and a ToolNode that re-ran its last
call on every visit, which would have tripled calls in the broadening loop. Both are fixed and
tested. The Store learns only what the user stated, so it never amplifies an LLM misreading.

**Cost.** The call counter is per machine, and the Store holds one user until there is sign-in.

### 7. One path for 20 postings or 350 (D7, D70, D68)
**Decision.** Every run is batched: the `Send` API fans out one reading task per 20 postings, two at
a time, and Python merges the results. Each finished batch is checkpointed.

**Why.** Batching only above 200 postings would mean two code paths, and the real limits are output
tokens and per-minute quotas, not the context window. A run stopped by a quota resumes without
re-reading finished batches.

**Cost.** A few extra LLM calls on small runs.

### 8. Failure is data, never a crash (D22, D49, D75, D82)
**Decision.** A custom fallback loop across vendors tells bad output from an outage. Each model is
tried in turn; if none succeeds, those that answered badly get one repair round with their rejected
answer, and those that were down are not called again. Job-API errors are recorded per search, and
a fatal one stops broadening but keeps what was fetched. If every brief model fails, a Python
template writes the same facts.

**Why.** LangChain's `with_fallbacks` re-raises the first error and hides that difference. And a
used-up quota once produced a brief saying no postings were found, the opposite of the truth. Now
the banner says the search failed. Every failure point is mapped to its test in
[FAILURES.md](FAILURES.md).

**Cost.** A transient outage can give a plainer, template-worded brief.

### 9. Keys never leave memory (D26, D53, D54, D15)
**Decision.** Keys stay `SecretStr` until the request is built; every printed error and log record
is redacted; request URLs never appear in errors; recordings are stripped of the app ID that Adzuna
embeds in its links.

**Why.** The `requests` library puts the Adzuna key in URLs and error messages, and a test reproduced
a full key in a raw traceback.

**Cost.** Full tracebacks only with `LOG_LEVEL=DEBUG`.

## Judgement a client can question

### 10. A hiring outlook you can audit (D20, D73, D88)
**Decision.** A fixed rule, not the LLM, picks the label. Employers posting in the last 30 days set
the level (under 10 Favourable, 10 to 74 Competitive, 75 or more Hard to fill). One dominant employer
moves it one step easier; a senior or lead request, or a hot pace (40% or more of the month's ads in
the last week, against about 23% for steady hiring), one step harder. The brief prints every step,
and its confidence is never above medium.

**Why.** The same data always gives the same label, and a client can argue with a rule. The Texas
run exposed a sampling flaw: reading 3 of 26 pages made 59% of the sample look recent, against 44%
by Adzuna's own count. Pace now uses Adzuna's count.

**Cost.** It measures demand only, never candidate supply, and the thresholds were set on one market
(Bangalore) and checked on a second (Texas).

### 11. Confidence from sample size (D72)
**Decision.** One rule for every insight: high from 30 postings, medium from 10, low below. One level
lower when a finding covers under half of the evidence, includes postings from a widened area, or
20% or more of the postings could not be read.

**Why.** A share measured on 30 postings is within about ±18 points at 95% confidence; on 10, about
±31. One rule explains itself in a sentence, and confidence tagged by an LLM would not be
reproducible.

**Cost.** A 30-salary pay band that covers only 10% of the postings shows medium, not high.

## How decisions were made

### 12. Measured, not guessed (D11, D39, D46, D79, D84)
**Decision.** Each prompt and rule was checked against live data, and the measurements changed the
design. Results are in [docs/evals/](evals/).

**Why.**

- Keyword search returned 28-32% on-title results, against 100% for title-only search, so keyword
  search was dropped.
- The brief evaluation cut sentences that went beyond the facts from 20% to 2%.
- One employer's boilerplate made "Artificial Intelligence" a Data Analyst skill, so lead skills now
  need two employers.

**Cost.** Small, single-labeller evaluations: directional, not benchmarks.
