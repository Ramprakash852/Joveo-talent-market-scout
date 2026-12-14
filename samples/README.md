# Sample runs

Two real runs of the agent on live Adzuna data, made on 2026-12-13 with the code in this repository.
Nothing in these folders is hand-edited:
- `brief.json` and `brief.md` are the files the run saved;
- `questions.md` is written from the run's checkpoint by `scripts/save_sample.py`;
- `transcript.txt` is the console output.

| | [Data Analyst, Bangalore](data-analyst-bangalore/) | [Engineer, Texas](engineer-texas/) |
|---|---|---|
| Request | clear: goes straight through (`--yes`) | ambiguous: pauses and asks 2 questions, then shows the search plan for approval |
| Answers given | none needed | Software Engineer; All of Texas; plan approved (Enter) |
| Search | Bangalore, last 30 days: every matching ad read (62 + 34) | Texas, last 30 days: 150 of the 1,289 ads Adzuna lists (pages 1, 11 and 20), plus Adzuna's own 7-day count |
| Adzuna calls | 3 | 3 pages + 1 count |
| Postings | 86 distinct, 44 the job | 147 distinct, 135 the job |
| Outlook | Competitive (39 employers; 36% posted in the last 7 days) | Hard to fill (at least 57 employers; 44% of the 1,289 ads posted in the last 7 days) |
| Pay band | INR 600,000 - 1,950,000 (5 disclosed salaries, low confidence) | USD 141,000 - 176,000 (middle 50% of 13, low confidence) |
| Models | gemini-3.5-flash-lite read every batch and wrote the brief; its first draft was rejected by Python's checks and the second passed | flash-lite read 7 of 8 batches; a 503 sent one batch to Groq's gpt-oss-20b in the live run |
| Audit | 117 figures recomputed: all match | 128 figures recomputed: all match |

Commands:

```bash
JOBS_SOURCE=adzuna scout run "Data Analyst, Bangalore" --yes
printf "1\n1\n\n" | JOBS_SOURCE=adzuna scout run "Engineer, Texas"
```

## The Texas run was replayed once

The live Texas run showed that when Adzuna lists more ads than we read, our sample's share of recent
ads depends on which pages we chose: 59% in the sample, against 44% by Adzuna's own count. The
outlook rule uses that share (D88).

So the run was fixed in code and replayed from its search step with
`python scripts/replay_from.py a0d37860dd8a fetch_postings`. The replay:
- forks the run's checkpoint before the search;
- reads the same pages back from the run's own recordings (no new paid calls);
- makes the one new 7-day count call (1 Adzuna call);
- rewrites the brief.

The transcript has both parts. The saved brief is the replayed one. In this run the label is the same
either way (44% is still over the 40% threshold), but it now rests on Adzuna's count, not on our page choice.

Readings of the replayed batches came from the development LLM cache where the prompt was unchanged.
The batch that Groq had read in the live run was read again by flash-lite.

## What to look for

- **The top banner (Texas)** says the market was sampled and what that means for the counts.
- **Every insight** carries a confidence tag, the number of postings behind it, and citations into the
  appendix (E1, E2, ... with links to the ads on Adzuna).
- **The audit line** at the end of the run notes.
- **Lead skills** need two employers. Texas leaves out Elasticsearch, Lucene and Appian, which come
  only from Elastic's own ads, and says so.
- **The run notes** list the questions, the search, the postings funnel and every assumption.
