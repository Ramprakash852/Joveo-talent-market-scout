# Sample runs

Two real runs of the agent on live Adzuna data, made on 2026-12-14 with the code in this repository.
Nothing in these folders is hand-edited:
- `brief.json` and `brief.md` are the brief the run saved; `hiring_plan.md` is the draft hiring plan
  built from it;
- `questions.md` is written from the run's checkpoint by `scripts/save_sample.py`;
- `transcript.txt` is the console output.

| | [Data Analyst, Bangalore](data-analyst-bangalore/) | [Engineer, Texas](engineer-texas/) |
|---|---|---|
| Request | clear: goes straight through (`--yes`) | ambiguous: pauses and asks 2 questions, then shows the search plan for approval |
| Answers given | none needed | Software Engineer; All of Texas; plan approved (Enter) |
| Search | Bangalore, last 30 days: every matching ad read (61 + 33) | Texas, last 30 days: 150 of the 1,273 ads Adzuna lists (pages 1, 11 and 20), plus Adzuna's own 7-day count |
| Adzuna calls | 3 | 3 pages + 1 count |
| Postings | 84 unique, 44 relevant, from 39 employers | 150 unique, 136 relevant, from 55 employers (in the sample) |
| Outlook | Hard to fill: Competitive by its 39 employers, one level harder because 41% posted in the last 7 days | Hard to fill: Competitive by at least 55 employers, one level harder because 45% of the 1,273 ads posted in the last 7 days |
| Pay band | INR 600,000 - 1,600,000 (3 disclosed salaries, low confidence) | USD 109,000 - 155,000 (middle 50% of 23, low confidence) |
| Brief | gemini-3.5-flash-lite; its first draft hedged a high-confidence finding, Python's checks sent it back, the second passed | gemini-3.5-flash-lite; its first draft sized the summary by the listed ads, Python's checks sent it back, the second passed |
| Audit | 121 figures recomputed: all match | 132 figures recomputed: all match |

Commands:

```bash
JOBS_SOURCE=adzuna scout run "Data Analyst, Bangalore" --yes
printf "1\n1\n\n" | JOBS_SOURCE=adzuna scout run "Engineer, Texas"
```

## What to look for

- **The top banner (Texas)** says the market was sampled and what that means for the counts.
- **The hiring outlook** shows its base, the recent-activity signal, the adjustment and the one final
  label, with the confidence and its basis.
- **Every insight** carries a confidence tag, the number of postings behind it, and citations into the
  appendix (E1, E2, ... with links to the ads on Adzuna).
- **The postings** in the run notes: fetched, unique, read, relevant, and the employers, salaries and
  skills among the relevant ones, each named the same way everywhere.
- **Lead skills** need two employers. Bangalore leaves out AI, Business Intelligence and Power BI, and
  Texas leaves out DevOps, because one employer named each; broad areas such as Data Analytics are
  marked apart from concrete skills.
- **The audit line** at the end of the run notes, and the rejected first drafts in the transcripts.
