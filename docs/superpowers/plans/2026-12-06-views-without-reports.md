# PAC's views without reports Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Visualization draws everything a run's files hold, whether its units have their reports or not; where only a report, or what only the run's Measure saves, can show something, it says so in place, beside the run's Measure button.

**Architecture:** PAC's cards are built from the units' files first, their reports adding what only a report holds (measures, status, the checks said from them, the depth informed, the interfaces); every card says whether its unit lacks its report (`Card.no_report`). What only Measure saves (a line's product not saved since its windows changed, a window's chains, a record's spectra) raises `NeedsMeasuring`, which the API answers 404 with `needs_measuring: true`. The frontend holds the run's measuring job in one context at the page, so its Measure button shows wherever something waits for it.

**Tech Stack:** Python 3.14, FastAPI, pydantic; React 19, TypeScript.

**Spec:** the user's words (2026-12-06): "Show the stuff even without report. Juste say no report in measures etc showing the button everywhere we could not show something because no reports". With the standing rules: views compute nothing (they read files and reports); checks saved one way.

## Global Constraints

- Views compute nothing: a card reads its unit's files and its report, never measures.
- The words: "No report" where a unit's report is missing; "Not saved: the run's Measure saves it." where a view reads what only Measure saves; the overviews' legend "no report", their counts "N without a report".
- One Measure job per run, the same everywhere it shows (its progress, its error).
- pyright 0 and ruff in PAC; PAC's suite; the frontend's eslint, `tsc -b --force` and build.

## Review Focus

- A unit with a result and no report: its card draws its files (profile, curve, column, picks), says "No report" where its measures go, and its status is none.
- A unit with neither result nor report (not inverted): its card says so, no "No report", no button.
- A section of fewer than two windows: 404 without `needs_measuring`, no button.
- A measured run: every card and view as before (the run's answers the same but for `no_report: false`).
- Measure pressed from a unit's card: the run card's callout shows the same job running, and every view reads again once it is done.

---

### Task 1: the cards from their files

**Files:** Modify `src/masw/io/quality/view.py`, `inversion.py`, `petro.py`, `dispersion.py`, `records.py`. Test: `tests/test_quality.py`.

**Interfaces:**
- Produces: `Card.no_report: bool = False`; `NO_REPORT = "no report"` (the legend's word; `UNMEASURED` and `NOT_MEASURED` gone); `States.add_no_report()`; the overview counts "N without a report".

- [x] **Step 1: Write the failing tests**, on the module's run (each on its own copy):
  - `test_an_inversion_newer_than_its_report_shows_its_files_and_no_report`: the card `inverted`, `no_report`, status `none`, no measures, convergence, fits or acceptance fractions; its title, settings, parameters, tuning, moves, curve and figures the measured card's; its profile the measured one's but `interface_shares` empty and `informed_depth_m` None.
  - `test_a_soil_column_without_its_report_shows_its_column`: the card's column the model file's (soils by `soil_name`, thicknesses, coordination numbers, water table depth), `no_report`, no fit, no measures; its cell "No report", its value the water table.
  - `test_a_run_saved_without_its_reports_says_so_until_it_is_measured`: every stage's overview "N without a report", legend "no report"; every card `no_report`, status none, what its files hold shown; after Measure, each as the measured run's.
  - A measured window's cards: `no_report` false, the rest as before.
- [x] **Step 2: Run them** against the code before: FAIL ("Not measured", no `no_report`).
- [x] **Step 3: Build each card from its files, the report adding its part.** The soil column from the model file (as sigpipe's measures copy it); the profile's bottom from the parameters' `bottom`.
- [x] **Step 4: PAC's suite.** Expected: PASS.

### Task 2: what only Measure saves, said so

**Files:** Modify `src/masw/io/quality/files.py` (`NeedsMeasuring`, raised by `line_product`), `inversion.py` (`inversion_chains`), `records.py` (`record_spectra`), `src/masw/api/main.py` (its handler). Test: `tests/test_quality.py`.

- [x] **Step 1: Write the failing tests**: `test_a_run_saved_before_its_line_says_so_until_it_is_measured` (the line's routes and chains 404, `needs_measuring` true, "Not saved: the run's Measure saves it."), `test_what_an_older_inversion_lacks_is_neither_shown_nor_made`, `test_a_records_card_shows_its_measures_against_their_limits` (a record's spectra); `test_a_line_with_one_window_left_needs_two_and_is_saved` keeps its 404 without `needs_measuring`.
- [x] **Step 2: Run them.** Expected: FAIL.
- [x] **Step 3: `NeedsMeasuring(Exception)`**, not a ValueError (the routes' 404s stay theirs); the app's handler answers it. A window's spectra and selection, which its imaging job saves, stay a plain 404.
- [x] **Step 4: PAC's suite.** Expected: PASS.

### Task 3: the frontend: "No report" and Measure in place

**Files:** Create `frontend/src/components/viz/Measure.tsx` (`MeasureProvider`, `MeasureCallout`). Modify `RunSummary.tsx`, `panel.tsx` (UnitCard), `InversionPanel.tsx` (its sections, chains and model table), `PetroPanel.tsx`, `PickedSection.tsx`, `RecordsPanel.tsx` (`SavedSpectrum`), `plots.tsx` (the soil column's water table), `useJson.ts` (`needsMeasuring`), `types.ts`, `VisualizationPage.tsx`.

- [x] **Step 1:** the measuring job from RunSummary into `MeasureProvider` (one per run, found again when the page comes back); `MeasureCallout` anywhere under it.
- [x] **Step 2:** UnitCard: `no_report` → a `MeasureCallout` "No report" where its measures go. ChainsView, the sections, pseudo-sections and a record's spectra: `needsMeasuring` → a `MeasureCallout` with the answer's words. The inversion's model table: what its files hold always, its report's rows with it.
- [x] **Step 3:** the profile plot without an informed depth draws no veil, without interface shares no interfaces' panel (as it did).
- [x] **Step 4:** eslint, `tsc -b --force`, build. Screenshots of every tab on a copy of the measured runs with reports removed (no report), Measure pressed from a card on it, and the measured runs' answers against the last ones.

### Task 4: records

- [x] TASKS.md's line; the ledger's rulings; final self-review.
