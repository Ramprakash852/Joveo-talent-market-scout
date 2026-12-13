# Intake evaluation

Run 2026-12-13 06:25 UTC. Calls answered by: `gemini-3.5-flash-lite` ×26.

## Part 1: first-round decisions, **14/14** correct

Scored on the exact set of question topics (an extra question is a failure), the market when there is no pause, and seniority words kept out of the role. *either* rows are shown, not scored.

| Request | Expected topics | Asked topics | Market | Role (seniority) | Questions asked | OK | Why this label |
|---|---|---|---|---|---|---|---|
| Data Analyst, Bangalore | no pause | no pause | in | Data Analyst (any) | - | ✓ | specific title, known city |
| Engineer, Texas | location, role | location, role | - | - | What type of engineer are you looking for? (options: Software Engineer / Civil Engineer / Mechanical Engineer / Electrical Engineer; default: Software Engineer)<br>Which area in Texas would you like to search? (options: All of Texas / Austin / Dallas / Houston; default: All of Texas) | ✓ | broad role family and a whole state |
| Senior Backend Engineer in Austin, TX | no pause | no pause | us | Backend Engineer (senior) | - | ✓ | specific; seniority goes to its own field |
| Marketing Manager, London | no pause | no pause | gb | Marketing Manager (any) | - | ✓ | specific title despite the word 'Manager' |
| Registered Nurse, Sydney | no pause | no pause | au | Registered Nurse (any) | - | ✓ | specific title, known city |
| Nurse, Manchester | no pause | no pause | gb | Nurse (any) | - | ✓ | 'Nurse' is one job market on its own |
| Python developer, remote, Germany | no pause | no pause | de | Python Developer (any) | - | ✓ | a whole country is a valid search area |
| Analyst | location, role | location, role | - | - | Where is the role based? (a city, region or country) (options: free text; default: -)<br>What type of analyst role are you hiring for? (options: Data Analyst / Business Analyst / Financial Analyst / Product Analyst; default: Data Analyst) | ✓ | broad role and no location |
| Data Scientist | location | location | - | - | Where is the role based? (a city, region or country) (options: free text; default: -) | ✓ | no location |
| Nurse, Dublin | location | location | - | - | Our job data does not cover Ireland. Which location in a covered country should I search? Covered: United Kingdom, United States, Austria, Australia, Belgium, Brazil, Canada, Switzerland, Germany, Spain, France, India, Italy, Mexico, Netherlands, New Zealand, Poland, Singapore, South Africa. (options: free text; default: -) | ✓ | Ireland is not covered: ask for a covered market, nothing else |
| Accountant in Cambridge | either | location | - | - | Which Cambridge location are you targeting? (options: Cambridge, United Kingdom / Cambridge, Massachusetts, United States; default: Cambridge, United Kingdom) | ✓ | England or Massachusetts: either is defensible |
| Software Engineer, Paris | no pause | no pause | fr | Software Engineer (any) | - | ✓ | Paris means France |
| Electrician, Toronto | no pause | no pause | ca | Electrician (any) | - | ✓ | specific trade, known city |
| Engineer in Bangalore | role | role | - | - | Which type of engineer are you looking for? (options: Software Engineer / Mechanical Engineer / Civil Engineer / Data Engineer; default: Software Engineer) | ✓ | broad role family, specific city |
| Data Analyst, Texas | location | location | - | - | Would you like to search all of Texas or focus on a specific area? (options: All of Texas / Austin / Dallas / Houston; default: All of Texas) | ✓ | a whole state: one city or statewide? |

## Part 2: conversations through pause and resume, **5/5** correct

| Request | Answers per round | Pauses | Final request | Notes recorded | OK | What it tests |
|---|---|---|---|---|---|---|
| Engineer, Texas | role: Software, location: any | 1 | Software Engineer · Texas (region), us | Engineer with software answer means Software Engineer<br>Texas with any location answer means All of Texas, United States<br>Answer 'Software' to 'What type of engineer are you looking for?': searched for Software Engineer in Texas<br>Answer 'any' to 'Which area in Texas would you like to search?': searched for Software Engineer in Texas | ✓ | 'any' means the broadest option, so no follow-up round |
| Engineer, Texas | role: not sure, location: not sure | 1 | Software Engineer · Texas (region), us | Engineer means Software Engineer<br>Texas means the state of Texas, United States | ✓ | 'not sure' means 'you choose': the offered defaults, recorded as defaults, no extra round |
| Engineer, Texas | role: both, location: Austin → role: (Enter), location: (Enter) | 2 | Software Engineer · Austin (city), us | Austin means Austin, Texas, United States.<br>Answer 'both' for engineer type was unclear, so defaulted to Software Engineer. | ✓ | 'both' is left to the model: at most one follow-up, and the outcome is recorded |
| Nurse, Dublin | location: London | 1 | Nurse · London (city), gb | London means London, England, United Kingdom<br>Answer 'London' to 'Our job data does not cover Ireland. Which location in a covered country should I search? Covered: United Kingdom, United States, Austria, Australia, Belgium, Brazil, Canada, Switzerland, Germany, Spain, France, India, Italy, Mexico, Netherlands, New Zealand, Poland, Singapore, South Africa.': searched for Nurse in London | ✓ | unsupported market fixed by the answer |
| Data Scientist | location: Berlin | 1 | Data Scientist · Berlin (city), de | Berlin means Berlin, Germany<br>Answer 'Berlin' to 'Where is the role based? (a city, region or country)': searched for Data Scientist in Berlin | ✓ | missing location supplied |
