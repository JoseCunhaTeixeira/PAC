# synthlines into PAC: the Modelling page

**Goal:** synthlines' app becomes PAC's Modelling page (the user, 2026-12-09: "port synthlines to pac, so modeling is a new tab in pac and we delete synthlines"): its server PAC's routes and jobs, its pages PAC's, its tests PAC's, its image PAC's backend image with SPECFEM2D inside; synthlines deleted.

**Architecture:** one app. A drawing is drawn, checked and saved on the Modelling page as it was in synthlines; its line, made by sigpipe on SPECFEM2D in a PAC job, is a profile of PAC's input folder, which the Compute pages open. PAC computes only what its pages draw, in one module (`masw/views.py`); everything else is sigpipe's.

**Source:** synthlines `2902b1c` (its app, tests, e2e, docs) on sigpipe `74ce93c`; the briefs of its Task 15 (watch the waves) and of its docker compose, retargeted to PAC.

**The user's answers (survey, 2026-12-09):** ported now, before Fable's review; the page's helpers in PAC, one module, a test keeping numpy out of the rest of PAC; `synthlines make` replaced by sigpipe's code alone, shown in sigpipe's docs.

## Decisions

1. **Drawings:** `data/drawings` (`MASW_DRAWINGS_DIR`) is synthlines' workspace as it was: a folder a drawing (its `drawing.json`, its line's `line.yaml`, sigpipe's `DESCRIPTION_FILE`, its wavelet's file, its chosen shot's `mesh/`), and beside them the files a drawing begins from (a line's YAML, a grid's HDF5, a section's JSON). A new drawing's line is PAC's preset `masw/presets/new_line.yaml` (synthlines' recipe, saved as sigpipe writes a description).
2. **A made line is a profile:** written into PAC's input folder (`data/input/<drawing>`) by sigpipe's `write_line`. A folder of that name that `write_line` did not write (no `DESCRIPTION_FILE`) is refused (409), never replaced; one it wrote is replaced. synthlines' run folder is gone.
3. **Its making is a PAC job:** kind `modelling`, its target the drawing; its progress SPECFEM2D's runs done of their total; stopped by PAC's `/jobs/{id}/stop`, nothing kept; one at a time with PAC's other jobs; `workers` in the request as PAC's processing has it, the page's field as PAC's forms keep theirs.
4. **The made line's records** are shown as PAC shows a profile's records (its gather route and component); synthlines' `Gather`, its route and the line kept in memory are gone.
5. **Routes** (PAC's have no `/api`): `GET /modelling/drawings` (the drawings and the starts); `POST /modelling/drawings` (201); `GET /modelling/drawings/{drawing}`; `POST /modelling/drawings/{drawing}/preview`, `/checks`, `/domain`, `/save` (204), `/wavelet`, `/run` (202, PAC's `Job`); `PUT /modelling/drawings/{drawing}/wavelet_file?name=`; `GET /modelling/machine`; `GET /modelling/soils`. Bodies and answers as synthlines' (`/run`'s body the drawing and `workers`).
6. **One of each:** the page on PAC's kit, theme, components (zoom, plots, gathers, colormaps, icons, tooltips, drag tools, number fields, stored settings, the job's panel), extended where synthlines' did more; synthlines' copies gone.
7. **Commands:** `synthlines app` is PAC's page; `synthlines make` is sigpipe's code (`read_description`, `model_line`, `write_line`), shown in sigpipe's docs.
8. **Image:** PAC's backend image builds SPECFEM2D by sigpipe's command in a stage of its own, with Gmsh's libraries; compose mounts `data/drawings`. PAC publishes it with SPECFEM2D v8.1.0 for the CPU (the user, 2026-12-09: "publishing the docker pac image with the specfem compiled directly inside"). A person building it compiles the tested release or another (sigpipe's install command gains `--version`, `--commit`, `--folder` and CUDA's generation), for the CPU or CUDA (an override compose file), or gives their own build in place of the stage (Docker's named build context). The image says where SPECFEM2D's source is (GPL-3.0).
9. **synthlines:** named nowhere but in the records (plans, specs, ledgers); its folder and its GitHub repository the user's (28 commits never pushed: the stop's survey).

## Tasks

1. **The backend** (helper): decisions 1–5 and 7's half in PAC's `src` and `tests`; the guard (`tests/test_no_old_workflow.py`) letting only `masw/views.py` import what computes; `sigpipe[silex,fullwave]`; the README's Modelling section. Checks: PAC's suite, ruff, pyright 0.
2. **The page** (helper, beside Task 1): decision 6 in `frontend/`; synthlines' vitest and e2e tests ported (`@playwright/test`, PAC's backend and the built page served); PAC's CI runs the e2e. Checks: lint, build, `npm test`, the e2e.
3. **synthlines gone** (mine): decision 9 in sigpipe and PACo; sigpipe's docs make a line by code (decision 7).
4. **The image** (helper, after Task 1): decision 8, sigpipe's install options with it; checked by `docker compose config` and scratch builds on the local sigpipe and core 0.3.0's wheel (compiled, and given a build), served and checked (the page's drawings listed, a small line made).
5. **Watch the waves** (helper, after Tasks 1 and 2): synthlines' Task 15 on PAC's page.

## Review focus

- A drawing named as one of the user's profiles (`ge_active_p1`): its making refused, the profile untouched.
- A job running when a line is asked: queued as PAC queues jobs, and stopped before it starts.
- The made line opened on the Active page: read as a profile (records, places), its runs computed.
- A drawing begun from a file outside `data/drawings`, or a name with a separator: refused.
- The page with SPECFEM2D missing: the machine says how to install it; checks and saves still work.
