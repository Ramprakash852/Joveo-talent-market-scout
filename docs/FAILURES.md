# Failure modes: what goes wrong, what the user sees, and the test that proves it

The agent must not crash or return garbage (assessment, step 6). Each row below names a failure, what
happens, and the offline test that shows it (`tests/...::test_name`).

Three rules hold throughout:
- **A run never crashes.** It either finishes with a brief that says what went wrong, or it stops
  in a state that can be resumed (`scout resume <thread>` continues from the last checkpoint).
- **The brief's top banner is written by Python, never by the LLM.** It says why evidence is missing
  or weak.
- **Brief model failures cost wording, never facts.** Every figure is Python's.

Exit codes: `0` a brief (possibly with a warning banner), `1` an error (resumable), `2` usage or
configuration, `3` stopped without a brief (e.g. an unsupported country), `130` interrupted.

## The job API (Adzuna)

| Failure | What happens | Test |
|---|---|---|
| Bad key, used-up quota, unknown market (404), redirect, an answer we cannot read | Fatal: no more calls this run; postings already fetched are kept. Banner: "The job search failed before finding any postings: …" (never "no postings found") or "The job search stopped early: …" | `unit/test_adzuna.py::test_fatal_means_stop_searching_in_this_run`, `integration/test_brief.py::test_a_job_search_that_fails_outright_gives_an_honest_brief_without_an_llm_call`, `…::test_a_job_search_that_stops_partway_keeps_its_postings_and_says_so` |
| Rate limit (HTTP 429) or quota wording | A quota error, never retried; as above | `unit/test_adzuna.py::test_quota_wording_is_read_only_where_it_cannot_be_our_query` |
| Server error or read timeout | One counted retry. A second failure is fatal, as above | `unit/test_adzuna.py::test_a_read_timeout_reached_adzuna_so_it_is_counted_and_retried_once`, `integration/test_search_tool.py::test_an_outage_keeps_what_was_fetched_and_stops_searching` |
| One title rejected (HTTP 400) | Only that title is skipped; the note says which | `integration/test_search_tool.py::test_a_rejected_query_skips_only_itself` |
| Fatal error while broadening | The ladder stops; the brief uses what was found | `integration/test_broadening.py::test_a_fatal_error_while_broadening_stops_the_ladder` |
| Per-run call budget reached | Stops before calling; noted | `unit/test_adzuna.py::test_the_per_run_budget_stops_before_calling` |
| Crash or Ctrl+C mid-search | Resume replays this run's saved pages instead of paying again | `integration/test_broadening.py::test_a_crash_while_broadening_resumes_without_paying_twice` |
| Malformed result or recording | Skipped; never fails a page or the run | `unit/test_offline.py::test_malformed_recordings_and_results_are_skipped` |
| Offline mode with no recordings | Banner says so and how to record | `unit/test_framing.py::test_offline_mode_without_recordings_says_so` |
| Offline run of a search never saved live (e.g. "Software Engineer, India") | "Offline replay" banner and header; counts are "saved ads", never "ads Adzuna lists"; no match says it proves nothing about the market; the web sidebar lists the saved searches (D91) | `unit/test_framing.py::test_an_offline_replay_says_so_and_never_calls_the_saved_counts_adzunas`, `…::test_an_offline_replay_that_finds_nothing_says_it_proves_nothing_about_the_market`, `unit/test_offline.py::test_saved_searches_list_each_search_once_so_people_know_what_offline_can_replay` |

## The LLMs

| Failure | What happens | Test |
|---|---|---|
| No LLM key at all | Exit 2 before the run, with the fix | `integration/test_cli.py::test_no_llm_key_stops_before_the_run_with_a_clear_message` |
| One model down or slow | The next model in the chain answers. The log names the provider's status and reason (D86): this found gemini-3.8-flash hitting a 504 deadline, now last in the brief chain (D87) | `unit/test_llm.py::test_outage_falls_back_to_the_next_model`, `…::test_failure_reasons_name_the_status_and_message_not_just_the_class` |
| Intake: every model down | Stops, resumable, answers kept | `integration/test_intake.py::test_llm_outage_keeps_the_run_resumable` |
| Intake: unusable answer | Stops with the reason (exit 3) | `integration/test_intake.py::test_unusable_model_output_stops_with_a_clear_reason` |
| Planner: malformed tool call, or none / outage | One repair round; no usable call searches the role title; an outage is resumable | `integration/test_planning.py::test_a_malformed_tool_call_gets_one_repair_round`, `…::test_planner_outage_keeps_the_run_resumable` |
| Reading: outage | Stops; resume reads only the unfinished batches | `integration/test_analysis.py::test_an_outage_in_one_batch_resumes_only_that_batch` |
| Reading: rate limit or daily quota | Stops at once, resumable (D69) | `integration/test_analysis.py::test_a_quota_stop_midway_resumes_with_only_the_batches_left` |
| Reading: no valid answer after a repair | That batch is recorded as unread and the run goes on. At 20% or more unread, a banner, and every finding one confidence level lower | `integration/test_analysis.py::test_a_batch_without_a_valid_answer_is_recorded_unread_and_the_run_goes_on`, `unit/test_framing.py::test_many_unread_postings_are_in_the_banner` |
| Brief: a draft claims the place widened when it did not, names Adzuna offline, or hedges a count with "in the few postings that say" | Rejected like any broken draft: one retry with the reason, then the template (D91) | `unit/test_report.py::test_a_claim_that_the_place_widened_is_rejected_when_it_did_not`, `…::test_an_offline_draft_may_not_name_adzuna_and_its_prompt_says_why` |
| Brief: a draft sizes the summary by the listed ads (or leaves out the relevant postings), writes the listed count as a total others are part of ("65 ads, of which 45 are relevant"), calls the market by another outlook label's word ("competitive" under Hard to fill), or hedges a high-confidence finding ("directional") | Rejected like any broken draft: one retry with the reason, then the template, which sizes the summary by the relevant postings and names the label once (D96) | `unit/test_report.py::test_a_summary_without_the_relevant_postings_count_is_sent_back`, `…::test_a_summary_sized_by_the_listed_count_is_sent_back`, `…::test_listed_is_never_written_as_the_total_the_relevant_postings_are_part_of`, `…::test_a_summary_may_not_give_the_market_a_second_outlook_label`, `…::test_an_insight_may_not_give_the_market_a_second_outlook_label`, `…::test_a_high_confidence_finding_is_stated_plainly_and_a_low_one_may_be_hedged` |
| Brief: a draft breaks Python's checks | One retry with the problems, then Python's template wording | `integration/test_brief.py::test_a_rejected_draft_is_rewritten_once_with_the_problems`, `…::test_a_draft_rejected_twice_falls_back_to_the_template` |
| Brief: every model down | Template wording; the run notes say why | `integration/test_brief.py::test_every_brief_model_down_still_gives_a_complete_brief_without_retrying` |
| Instructions planted in posting text | Treated as data (tagged and escaped); Markdown escaped; ignored in the live eval | `unit/test_report.py::test_text_from_postings_and_the_llm_cannot_inject_markup`, [evals/brief.md](evals/brief.md) |

## The data

| Failure | What happens | Test |
|---|---|---|
| No postings for the job (niche role, small place) | Broadens at most twice; then no LLM call and an honest brief | `integration/test_brief.py::test_no_postings_means_no_llm_call_and_an_honest_brief` |
| Too few postings | Broadens (further back, then a wider place); under 30, an "insufficient evidence" banner | `integration/test_broadening.py::test_a_thin_city_widens_to_its_region_and_then_has_enough`, `unit/test_framing.py::test_thin_and_empty_evidence_get_python_banners` |
| The market is bigger than what we read (e.g. 150 of 1,289 ads) | A "Sampled" banner; counts are of the sample, employers "at least N"; pace from Adzuna's own 7-day count, not from the pages we chose (D88). If that count fails, the pages are kept and the error is noted | `unit/test_framing.py::test_a_sampled_market_says_so_counts_employers_as_a_floor_and_takes_pace_from_adzuna`, `integration/test_brief.py::test_a_sampled_market_gets_adzunas_counts_through_the_graph`, `integration/test_search_tool.py::test_a_failed_count_keeps_the_pages_and_says_so` |
| The place had to be widened | Banner, the requested place's own figures, outlook judged there | `integration/test_brief.py::test_a_widened_place_shows_the_place_itself_and_judges_the_outlook_there` |
| No salary disclosed / too few | Says so; no band below 3 usable salaries | `unit/test_framing.py::test_no_band_and_no_skills_are_stated_honestly` |
| Hourly or monthly figures, typos | Left out and counted (D83); never a band made of mixed periods | `unit/test_market.py::test_mixed_periods_never_make_a_band_out_of_hourly_figures`, `…::test_hourly_or_monthly_figures_under_the_annual_floor_are_left_out_and_counted`, `…::test_a_figure_over_four_times_the_median_is_left_out_as_a_typo` |
| Another currency asked for (or remembered) | Salaries stay in the market's currency as written; only the band is also shown converted, at ECB reference rates fixed in code with their date, and the audit recomputes it (D92). No band: the note says there is nothing to convert | `unit/test_framing.py::test_another_currency_keeps_the_employers_figures_and_converts_only_the_band`, `unit/test_report.py::test_the_currency_note_reaches_the_prompt_and_the_header` |
| One employer's boilerplate repeated across its ads | Lead skills need two employers (D84) | `unit/test_framing.py::test_lead_skills_need_two_employers_and_say_what_was_left_out` |
| A bug in our own counting | The audit lists it in the brief, never hidden (D78) | `integration/test_brief.py::test_an_audit_mismatch_is_shown_in_the_brief_never_hidden` |
| Remembered preference no longer valid (edited by hand, an older version) | Ignored, never trusted; the run uses the market's defaults (D93) | `unit/test_memory.py::test_a_value_that_is_no_longer_valid_is_ignored_not_trusted` |
| The Store changes while a run waits at a pause | The run keeps the preferences it read at the start (a snapshot in its state) | `integration/test_memory.py::test_a_resumed_run_keeps_the_preferences_it_started_with` |

## Running the agent

| Failure | What happens | Test |
|---|---|---|
| Ctrl+C or closed input | Exit 130, and the exact `scout resume` command | `integration/test_cli.py::test_ctrl_c_exits_with_130` |
| A crash anywhere | Checkpoint after every step; `scout resume` continues | `integration/test_cli.py::test_resume_continues_a_crashed_run` |
| The code changes while `scout web` is running (an update, an edit) | The page keeps running the code it started with: `scout web` turns Streamlit's file watcher off. With it on, Streamlit re-imported the app's modules while the cached graph kept the old ones, so resuming a run failed in `search_jobs` ("Input should be a valid dictionary or instance of HiringRequest"). Restart `scout web` to use new code; reopen the run by its thread id | `integration/test_cli.py::test_web_starts_streamlit_on_localhost_only` |
| Unknown thread id | A one-line error | `integration/test_cli.py::test_resume_unknown_thread` |
| A country Adzuna does not cover | Asks for a covered one, then stops (exit 3) | `integration/test_intake.py::test_unsupported_market_is_asked_then_stops_with_a_clear_reason` |
| A brief with no evidence, then its hiring plan | The draft plan says no postings were found, lists no must-haves and keeps the brief's banner | `unit/test_hiring_plan.py::test_no_evidence_gives_an_honest_empty_plan`, `…::test_a_plan_is_a_draft_and_carries_the_brief_banner_first` |
| A brief saved before employer counts (D84) | Its hiring plan still builds, from posting counts | `unit/test_hiring_plan.py::test_a_brief_saved_before_employer_counts_still_gets_a_plan` |

## Known gaps (not handled)

- **The LLM can mix up two counts in a sentence.** For example "out of 66 listed, 48 are this role",
  when 48 is out of the 85 read. That is meaning, which Python cannot check. Every figure is shown
  with its basis and posting ids, so a reader can verify it ([evals/brief.md](evals/brief.md)).
- **Salary periods are inferred from magnitude, not read from the ad.** A monthly figure above the
  currency's annual floor and within a quarter of the median would pass. The floors are assumptions.
- **Two scout processes at the same moment could lose an Adzuna call count** (D52).
