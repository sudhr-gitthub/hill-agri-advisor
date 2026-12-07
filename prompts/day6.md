# DAY 6 — Full testing, cleanup, final report, paper-revision results, viva material

Read `AGENTS.md` and `PROGRESS.md` first. Finish any unfinished earlier day. Run `python scripts/verify.py` after every task.

## Task 1 — Clean-machine test
Delete `.venv` (only inside this project), recreate it from `requirements.txt` and follow `README.md` exactly as a new user would on Windows. Fix every missing dependency or wrong instruction. Time how long a clean setup takes and write it in the README.

## Task 2 — Full test and quality pass
- Run the entire test suite; add tests for any module still uncovered (print a coverage summary with `pytest --cov` if `pytest-cov` installs fine).
- Run `black` on all code. Search for dead code, unused files, duplicated helpers, hard-coded paths and unclear names; fix them. Re-run the scan for `TODO`, `FIXME`, `pass`-only bodies, fake constants. The project must be free of placeholders.
- Re-run the main experiments once from scratch with the final code (`python -m src.models.crop_baselines`, the stack, the irrigation evaluation) and make sure every file in `results/` matches the final code. Record the run time of each step in `results/runtime.json`.

## Task 3 — Scenario demonstration
For Coimbatore (plain), Coonoor, Ooty and Kodaikanal with realistic soil values, run the full advisory (live API if available) and save `results/scenario_report.md` with the real outputs: crop, irrigation, fertilizer, alerts, SHAP sentences. Add 3 short paragraphs on what differs and why. If the web app is available, take screenshots of the same scenarios.

## Task 4 — Paper-revision material (`docs/final/Results_for_Paper.md`)
This is the most valuable file for the team. Build it from the real result files only:
1. A table that maps each reviewer comment R1-R8 (AGENTS.md section 2) to the experiment that answers it, the result file and a two-sentence summary of the finding.
2. A ready-to-paste "Results" section in IEEE style (Section VI of the old paper turned into measured results): datasets used and their synthetic parts, crop recommendation table (baselines, stack, tuned), ablation table with tests, domain-gap table and figure, rain model table, irrigation table with water saving, ablation and sensitivity, fertilizer table, API latency and caching figures, SHAP examples. Use the real numbers with mean +/- std.
3. A rewritten "Limitations" section that is honest: synthetic hill crops, synthetic 7-day windows, rule-derived fertilizer labels, simulator assumptions, no field trial.
4. A short "what to change in the paper text" list: new abstract sentences with real numbers, the terrain-integration explanation (AGENTS.md section 7, with the equations), updated contributions, updated references added during the project (with DOIs or URLs you actually verified), and a note that typographical artifacts flagged by reviewers (merged words, table alignment) must be fixed in the LaTeX source.
Do not claim anything the results do not show.

## Task 5 — Final documents (Word `.docx`, written for beginners, using `scripts/make_notes_docx.py` or python-docx)
Put them in `docs/final/`:
- `Project_Report.docx`: abstract, introduction, problem statement, objectives, literature review (use the table in `Literature_Review_Smart_Agriculture.xlsx` if it is in the project, otherwise the five papers from the paper's references), system architecture, datasets, methodology for each module, implementation, results, discussion, limitations, conclusion and future work, references. Plain English; every figure has a caption and a one-line explanation.
- `Viva_QA.docx`: at least 40 questions with short, simple answers on data, each model, SHAP, the simulator, the web app, limitations and "why is this different from the 5 papers".
- `Demo_Script.docx`: a 5-minute demo walk-through, click by click, with what to say.
- `User_Guide.docx`: 2 pages for a farmer or an extension officer.
- `Guide_Progress_Summary.txt`: all six daily logs combined with a day-by-day summary table.

## Task 6 — Final day documentation
`docs/daily_logs/day6_log.txt`, `docs/notes/day6_notes.md` and `.docx` (notes topics: testing and why we test, reading the results tables, what limitations are and why being honest makes a project stronger, how to present a project). Finalise `README.md` (features, screenshots, setup, usage, project structure, results summary, limitations, credits and data sources). Add `docs/FINAL_CHECKLIST.txt` showing each requirement of the problem statement (crop, irrigation, fertilizer, best practices, web app, productivity and water saving evidence, sustainability) with the file or page that proves it.

## Task 7 — Last verification
Run `python scripts/verify.py`, the full test suite, start the app once and walk the whole journey. Print a final summary in the terminal: number of source files, tests passed, result files, documents created, and the three biggest limitations.

## Day 6 acceptance checks (the GitHub push is included)
Everything above exists; `verify.py` passes; the app works from a clean install; no placeholders; every number in the docs appears in a `results/` file.

## Final task of Day 6 — Push to GitHub
Follow AGENTS.md section 9: verify, check nothing large or secret is staged, commit as `Day 6: ...`, push to https://github.com/sudhr-gitthub/hill-agri-advisor, and record the commit hash and push result in `docs/daily_logs/day6_log.txt` and `PROGRESS.md`. Also create and push the tag v1.0. If the push fails, log the error in `docs/NEEDS_FROM_USER.md` and continue.

**Project complete. Write the final summary to `PROGRESS.md` and stop.**
