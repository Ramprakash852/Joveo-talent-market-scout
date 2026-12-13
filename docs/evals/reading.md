# Posting reading: a check against labels (Phase 9)

**What was checked.** Whether the LLM's `same_job` answer agrees with a labelled set: the 91
distinct postings of the Phase 7 live run for "Data Analyst, Bangalore" (30 days, 25 km), labelled
by one design agent (48 of 91 judged truly Data Analyst jobs). Model: Gemini flash-lite, thinking
"minimal", batches of 20. The recorded postings are not in the repository (Adzuna's data is not
redistributed), so this check is described, not committed as a script.

**Result.** 82 postings compared (the others were merged as reposts): **84% agreement** (69 of 82).

| | Labels: same job | Labels: other job |
|---|---|---|
| LLM: same job | 40 | 7 |
| LLM: other job | 6 | 29 |

- The 7 "LLM yes, labels no" are adjacent roles: data management, data governance, data operations.
- The 6 "LLM no, labels yes" include two J&J "Senior Analyst, Reporting & Analytics" ads whose
  snippet is only the employer's introduction, and a "Sr. Data Analyst" title that is, by its text,
  a supply-chain buying job: there the model is right and the label is wrong.
- Changing the prompt (decide from the title when the text is only the employer's introduction;
  skills only as candidate requirements) moved agreement from 83% to 84%. It did not stop every
  employer-introduction word from being read as a skill: "Artificial Intelligence" still appeared
  twice. Skills named in only 12 of 48 evidence postings are a weak signal, and the brief says so.

**Per searched title** (same run): "Data Analyst" found 63 distinct postings, 47 the same job;
"Reporting Analyst" found 22, 1 the same job. The planner's variant brought in other jobs, which
the brief can now report.

**Limits.** One labeller (itself a model), one market, 82 postings. The agreement number shows the
reading is sensible, not that it is accurate to a stated level.
