# Planner evaluation

Run 2026-12-13 07:11 UTC. Calls answered by: `openai/gpt-oss-120b` ×3, `gemini-3.5-flash-lite` ×9.

**10/12** raw tool calls needed no correction at all. A case is clean only if the guardrails changed nothing: same titles in the same order, all matched on the title, and the same place. Silent changes count too. The last four requests are not hinted at by the prompt.

| Request | Model's raw call | Final plan | Corrections | OK |
|---|---|---|---|---|
| Data Analyst · Bangalore (city, seniority any, any) | Data Analyst · Reporting Analyst · Insights Analyst / where=Bangalore / 1 call(s) | Data Analyst · Reporting Analyst · Insights Analyst / Bangalore | none | ✓ |
| Backend Engineer · Austin (city, seniority senior, any) | Backend Engineer · Server Engineer · Platform Engineer / where=Austin / 1 call(s) | Backend Engineer · Server Engineer · Platform Engineer / Austin | none | ✓ |
| Registered Nurse · Sydney (city, seniority any, any) | Registered Nurse · Staff Nurse / where=Sydney / 1 call(s) | Registered Nurse · Staff Nurse / Sydney | none | ✓ |
| Software Engineer · Texas (region, seniority any, any) | Software Engineer · Software Developer / where=Texas / 1 call(s) | Software Engineer · Software Developer / Texas | none | ✓ |
| Python Developer · Germany (country, seniority any, remote) | Python Developer · Python Software Engineer / where=Germany / 1 call(s) | Python Developer · Python Software Engineer / Germany | none | ✓ |
| Electrician · Toronto (city, seniority any, any) | Electrician · Electrical Technician / where=Toronto / 1 call(s) | Electrician · Electrical Technician / Toronto | none | ✓ |
| Marketing Manager · London (city, seniority any, any) | Marketing Manager · Marketing Lead · Marketing Specialist / where=London / 1 call(s) | Marketing Manager · Marketing Lead · Marketing Specialist / London | none | ✓ |
| Accountant · Mumbai (city, seniority any, any) | Accountant · Accounts Executive / where=Mumbai / 1 call(s) | Accountant · Accounts Executive / Mumbai | none | ✓ |
| Junior Doctor · London (city, seniority any, any) | Junior Doctor · Foundation Doctor / where=London / 1 call(s) | Junior Doctor · Foundation Doctor / London | none | ✓ |
| C++ Developer · Berlin (city, seniority any, any) | C++ Developer · C++ Software Engineer / where=Berlin / 1 call(s) | C++ Developer · C++ Software Engineer / Berlin | none | ✓ |
| Data Engineer · India (country, seniority any, any) | Data Engineer · Big Data Engineer · ETL Developer / where=India / 1 call(s) | Data Engineer · ETL Developer / India | Left out titles that would only repeat results: Big Data Engineer (already covered by 'Data Engineer') | ✗ |
| Nurse · Manchester (city, seniority any, any) | Nurse · Staff Nurse · Registered Nurse / where=Manchester / 1 call(s) | Nurse / Manchester | Left out titles that would only repeat results: Staff Nurse (already covered by 'Nurse'), Registered Nurse (already covered by 'Nurse') | ✗ |
