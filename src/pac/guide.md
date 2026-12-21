# PAC's guide

PAC is a web app for MASW: it turns seismic records into dispersion images, picked curves and Vs
models; it also models synthetic profiles. This guide has one section per page of its menu (the
Processing and Modeling apps) and one on your data. Each section says what the page is for, its steps in order,
and where the results go.

## Your data

Where to put your own seismic records so that PAC lists them as profiles, and where PAC writes what
it computes.

1. Make one folder per profile in `data/records/` (in your PAC folder), for example
   `data/records/my_profile/`. No restart is needed: the profile then shows in the **Profile** list of
   the Active, Passive and Passive-active pages.
2. Put the records directly in it, one file per record, in any format ObsPy can read (for example
   SEG-2 `.dat`). Every file that is not `.yaml` or `.json` is a record (hidden files are skipped).
   All records share one sampling frequency and hold one trace per receiver.
3. Add `receiver_positions.yaml`: one entry per trace, in the trace order of the records, with x_m
   and z_m in metres.
   ```yaml
   - {x_m: 0.0, z_m: 0.0}
   - {x_m: 2.0, z_m: 0.0}
   ```
4. For an active profile (one shot per record), add `source_positions.yaml`: each record's file name
   with its shot's position. It lists every record and nothing else. A profile without this file is
   passive.
   ```yaml
   file1.dat: {x_m: -4.0, z_m: 0.0}
   file2.dat: {x_m: 30.0, z_m: 0.0}
   ```

If PAC cannot read a profile, the page says why. At its first start, an empty `data/records` gets
two test profiles to try, `test_active_profile` and `test_passive_profile`.

Results: PAC writes `data/processing/<profile>/<run>/`, one folder per run (each time you compute a
profile, named by its date and time in UTC, for example `20260926-101557-75d0`; the pages say your
local time), with one `xmid_<position>` folder per window. Dispersion picking, Seismic inversion, Petrophysical inversion and Processing's
Visualization list the runs, the most recent first. Synthetic profiles modeled in the Modeling app are
kept in `data/modeling/` and listed with your profiles, tagged "synthetic" (a name that a profile of
yours and a drawing's records both hold is refused until one is renamed). A PAC folder from before
keeps `data/input` and `data/output`: move what they hold into `data/records` and `data/processing`
once, as the README's section "Moving to PAC's new folder names (once)" says.

## Active

Computes a dispersion image for each MASW window along an active profile, stacking the shots that fall
in the window. Menu: Processing app, Compute group.

1. Choose the profile in **Profile**. The **Acquisition** card sums up its records, receivers, profile
   length, duration and sampling; **Every record** lists each file with its shot's place. The profile
   needs `source_positions.yaml`: without it the page says "No shot positions".
2. In **MASW windows**, set **Length** (receivers per window; its length in metres shows under the
   field) and **Step** (receivers from one window to the next). **Nearest shot** and
   **Farthest shot** (m from the window's centre; empty: 0 and no limit) bound which shots a window
   stacks. The plot counts the shots, receivers and windows; hover a window for its receivers and
   the shots it stacks.
3. In **Preprocessing**, each shot first goes through two rows:
   - **Signal muting**: **Mute** keeps the surface waves, **Off** leaves the records as they are.
     With **Mute**, set **Trigger delay** (s from the record's start to the shot; empty: 0),
     **From** and **To** (s, the kept time window), **Slowest** and **Fastest** (m/s: slower or
     faster arrivals are muted), **Signal width** (s kept after the slowest arrival) and **Taper**
     (samples over which the mute fades). **Preview on** previews the muting on a record.
   - **Spectral filtering**: **IIR** is a band-pass with **Low cut**, **High cut** (Hz; empty:
     0.95 × Nyquist) and **Order**; **Off** keeps every frequency. **Preview on** shows a record's
     spectrum with the band kept marked.
4. In **Dispersion image**, set **Frequencies** (**From**, **To**, Hz) and **Phase velocities**
   (**From**, **To**, m/s, and **Steps**, how many velocities). **Dispersion image stacking** says
   how a window's shots' images add up: **Linear** (every shot counts) or **Root** (what most shots
   share; **Root n** is its order).
5. A value out of its limits turns red with the reason under it, and the bar at the foot of the page
   counts the values to fix. The bar also reads "N windows to compute"; **workers** is how many
   windows run at once. Click **Compute**; **Stop** ends the run and keeps the windows done.
   Afterwards **Compute again** and the links **Pick the curves** and **Review** show.

Results: a new run in `data/processing/<profile>/<run>/`, with one `xmid_<position>` folder per
window (xmid is the window's middle, in metres). Dispersion picking and Processing's Visualization
list it, the newest run first.

## Passive

Computes a dispersion image for each MASW window from ambient noise: each record is cut into
segments, which are cleaned, correlated and stacked into virtual shots, then imaged. No shot
positions are needed. Menu: Processing app, Compute group.

1. Choose the profile in **Profile**. The **Acquisition** card sums up its records, receivers, profile
   length, duration and sampling.
2. In **MASW windows**, set **Length** (receivers per window; its length in metres shows under the
   field) and **Step** (receivers from one window to the next). The plot counts the receivers and
   windows; hover a window for its receivers and the records it stacks.
3. In **Preprocessing**, **Spectral filtering**: **IIR** is a band-pass with **Low cut**,
   **High cut** (Hz; empty: 0.95 × Nyquist) and **Order**; **Off** keeps every frequency.
   **Preview on** shows a record's spectrum with the band kept marked.
4. In **Interferometry** (segments cleaned, correlated, then stacked into virtual shots), go through
   its rows:
   - **Slicing**: **Segment** (s) is the length of each noise segment; **Step** (s) the time between
     segment starts (empty: end to end).
   - **Segment selection** keeps the segments whose energy travels along the profile: **Threshold**
     (minimum fraction of one-way f-k energy, 0 to 1), **Slowest** and **Fastest** (m/s; empty: open on
     that side).
   - **Spectral whitening** flattens each segment's spectrum: **Off**, **One-bit** or
     **One-bit, tapered** (**From** and **To** in Hz, **Taper** in Hz).
   - **Temporal normalization** evens out loud and quiet moments: **Off** or **One-bit**.
   - **Correlation stacking** says how the segments' correlations add up: **Linear**,
     **Phase-weighted** (**Power ν**) or **Root** (**Root n**).
5. In **Dispersion image**, set **Frequencies** (**From**, **To**, Hz) and **Phase velocities**
   (**From**, **To**, m/s, and **Steps**, how many velocities).
6. A value out of its limits turns red with the reason under it, and the bar at the foot of the page
   counts the values to fix. The bar also reads "N windows to compute"; **workers** is how many
   windows run at once. Click **Compute**; **Stop** ends the run and keeps the windows done.
   Afterwards **Compute again** and the links **Pick the curves** and **Review** show.

Results: a new run in `data/processing/<profile>/<run>/`, with one `xmid_<position>` folder per
window (xmid is the window's middle, in metres). Dispersion picking and Processing's Visualization
list it, the newest run first.

## Passive-active

Treats the shots of an active profile as noise: each shot is correlated with the nearest receiver, a
window's correlations are stacked, and the result is imaged. It needs shot positions, as Active
does. Menu: Processing app, Compute group.

1. Choose the profile in **Profile**: one with `source_positions.yaml` (without it the page says "No
   shot positions").
2. In **MASW windows**, set **Length** (receivers per window; its length in metres shows under the
   field), **Step** (receivers from one window to the next), **Nearest shot** and **Farthest shot**
   (m from the window's centre; empty: 0 and no limit). The plot counts the shots, receivers and
   windows.
3. In **Preprocessing**, each shot first goes through two rows:
   - **Signal muting**: **Mute** keeps the surface waves, **Off** leaves the records as they are.
     With **Mute**, set **Trigger delay** (s from the record's start to the shot; empty: 0),
     **From** and **To** (s, the kept time window), **Slowest** and **Fastest** (m/s: slower or
     faster arrivals are muted), **Signal width** (s kept after the slowest arrival) and **Taper**
     (samples over which the mute fades). **Preview on** previews the muting on a record.
   - **Spectral filtering**: **IIR** is a band-pass with **Low cut**, **High cut** (Hz; empty:
     0.95 × Nyquist) and **Order**; **Off** keeps every frequency. **Preview on** shows a record's
     spectrum with the band kept marked.
4. In **Interferometry** (shots correlated with the nearest receiver, then stacked),
   **Correlation stacking** says how the shots' correlations add up: **Linear**, **Phase-weighted**
   (**Power ν**) or **Root** (**Root n**).
5. In **Dispersion image**, set **Frequencies** (**From**, **To**, Hz) and **Phase velocities**
   (**From**, **To**, m/s, and **Steps**, how many velocities).
6. A value out of its limits turns red with the reason under it, and the bar at the foot of the page
   counts the values to fix. The bar also reads "N windows to compute"; **workers** is how many
   windows run at once. Click **Compute**; **Stop** ends the run and keeps the windows done.
   Afterwards **Compute again** and the links **Pick the curves** and **Review** show.

Results: a new run in `data/processing/<profile>/<run>/`, with one `xmid_<position>` folder per
window (xmid is the window's middle, in metres). Dispersion picking and Processing's Visualization
list it, the newest run first.

## Dispersion picking

Picks the dispersion curves on the image of each window of a run, by hand or with Auto-pick, for the
inversions. Menu: Processing app, Analyze group.

1. Choose **Profile** and **Run** (the newest run opens first; a run with no windows says "This run
   has no window."). While the run is being computed, or a job inverts or measures it, the page
   says so and nothing is picked or deleted; it is free again when that ends.
2. The **Windows** card shows the run's windows along the profile, each coloured by how its curve was
   picked: automatically, by hand, or not (the legend names the colours), with a badge "N/M picked". Click a window,
   or press ← and →, to open its image.
3. To pick a curve by hand, work through the three steps under the image (its card's head holds four
   icon tools: Lasso, Select, Hand and Zoom; Lasso is on by default). **Lasso a ridge**: draw a loop
   around one mode on the image, and the picker follows its ridge. Then type the mode number in the
   field after **Its mode rayleigh_** (0 is rayleigh_0, the fundamental mode; the field opens on the
   window's next free mode). Then click **Pick**. **Clear lasso** drops the loop.
4. Or click **Auto-pick rayleigh_0**: it picks the window's fundamental mode as PACo picks a
   profile, replaces the window's rayleigh_0 and keeps your other curves. The field **λ ≤** beside it
   is the longest wavelength it keeps, in window lengths (empty: any). If it finds none, it says so:
   lasso the mode instead.
5. **Picked curves** lists the window's curves, each with its number of points and **Automatic** or
   **By hand**; the bin beside a curve deletes it.
6. **Pseudo-sections** shows each mode's picks along the profile (**Vertical axis**: **Frequency** or
   **Wavelength**). Click a column to open its window.

Results: each pick is saved in its window's folder of the run,
`data/processing/<profile>/<run>/xmid_<position>/`; what a pick replaces is not deleted but goes to
that window's `replaced/` folder. Seismic inversion and Petrophysical inversion read the picks;
Processing's Visualization shows them.

## Seismic inversion

Inverts the picked curves of a run into Vs profiles, window by window. Menu: Processing app, Analyze
group.

1. Choose **Profile** and **Run** (the newest run opens first). A run with no picked curve says "No
   curve picked in this run": pick first, in Dispersion picking. While the run is being computed, or
   another job works on it, **Invert** waits for its end.
2. In **Curves to invert**, switch on the modes to invert (one chip per picked mode, such as
   **rayleigh_0**, with its number of windows), then choose the windows on the rail: click a window,
   or press and drag across several; **All** and **None** set them all. The counter reads "N of M
   windows". A window you left out at PACo's picks is marked **left out**.
3. In **Layers**, choose how the layers are found:
   - **By the data**: the inversion finds the number, thickness and Vs of the layers. **Vs from**
     and **Vs to** (m/s; empty: half the slowest pick, and 3 × the fastest), **Deepest interface**
     (m; empty: half the longest picked wavelength) and **Max layers** (half-space included) bound
     it.
   - **Fixed**: you give the layers, top down and the half-space last, in a table: each layer's
     **Thickness (m)** and **Vs (m/s)** as a min and a max, or fixed to one value with the lock
     beside it (the half-space has no thickness). The + button adds a layer; each layer can be
     copied, removed or dragged elsewhere; at least one value must stay free.
   - Either way, **Vs drop** (%, the largest drop of Vs from the layer above; 0: Vs only increases
     with depth) and **Vp/Vs** (Vp over Vs in every layer) apply.
4. In **Sampling**, set **Iterations** (per chain, burn-in included), **Burn-in** (dropped at each
   chain's start; empty: a quarter of the iterations) and **Chains** (two at least; compared to
   check convergence).
5. The bar reads "N windows to invert"; **workers** is how many chains run at once. Click
   **Invert**; **Stop** keeps what finished. Afterwards follow **See the models**.

Results: each window's model is saved in its folder of the run,
`data/processing/<profile>/<run>/xmid_<position>/`. Processing's Visualization shows them in its
**Seismic inversion** tab.

## Petrophysical inversion

Inverts the fundamental mode (rayleigh_0) of each window into a soil column, with a Silex model (a
trained network). Menu: Processing app, Analyze group.

1. Choose **Profile** and **Run** (the newest run opens first). A run with no rayleigh_0 picked says
   "No fundamental mode picked in this run": pick it first, in Dispersion picking. While the run is
   being computed, or another job works on it, **Invert** waits for its end.
2. In **Curves to invert**, choose the windows on the rail: click a window, or press and drag across
   several; **All** and **None** set them all. The counter reads "N of M windows".
3. In **Silex model**, choose the model in the list ("Each model is trained for one site"); a profile
   under it says what it was trained on. Until you choose one, PAC takes the model that covers the
   most of the run's windows, marked "covers the most windows". For your site's own model, click
   **Import a model** and choose a zip of its folder (`network.keras`, `card.json`,
   `vocabulary.json`); it is listed under the name in `card.json`. A refused zip says why ("This
   model was not imported").
4. The bar reads "N windows to invert"; **workers** is how many windows run at once. Click
   **Invert**; **Stop** keeps what finished. Afterwards follow **See the sections**.

Results: each window's soil column is saved in its folder of the run,
`data/processing/<profile>/<run>/xmid_<position>/`. Processing's Visualization shows them in its
**Petrophysics** tab. Imported Silex models are kept in `data/silex_models`.

## Processing's Visualization

Reviews one run: its settings, its windows along the profile coloured by their checks,
and, for the window or record you select, its image, picks, Vs model and soils. Menu: Processing
app, Review group (the page is named **Visualization**).

1. Choose **Profile** and **Run** (the newest run opens first; from the menu, the run and window
   last looked at on Dispersion picking or the inversion pages). **Records only** shows a
   profile's records with no run. A run the AI agent computed, then dropped for another,
   says **replaced**.
2. The run card gives the profile, who made the run (**PACo**, or **User** on PAC's pages; none
   for a run made by code), its processing mode, when the run began and, if it did not complete,
   how it ended. Its settings are tiles, each with every value it ran with (a filter's kind and
   order, a stack's n or ν). **History** says when, where, who and what was done:
   PACo's steps (or the profile computed), then your changes on PAC's pages, the same change to
   windows in a row one line; **See the set** opens a step's set as it was asked, the row kept
   marked. Where the card says units lack their report or products are not saved, **Measure**
   makes them. While the run is being computed, or a job works on it, the card says so: no
   **Measure** until it ends, and the profile's sections show then.
3. Pick a stage in the tabs **Records**, **Dispersion**, **Seismic inversion** and **Petrophysics**,
   each with how many units are done. The profile from above shows the shots, receivers and windows
   coloured by their checks against their limits: click a window (a shot, on **Records**) to select
   it, or step with ← and →. The selected window marks its receivers and the shots it stacks.
4. The selected unit's card has the folds **Settings** (the values it ran with, and why where the
   assistant chose them), **Checks** (its measures against their limits, PACo's checks and what
   it holds: a table for each thing they describe, as the image, the curve and the shots of a
   window; a row yellow for information, its limit saying "for information" (the badge stays),
   orange beyond its limit or marked by PACo, red where a check refused it) and **Saved
   figures**. Its badge says its most serious row: **Within limits**, **Beyond limits**
   (orange), **Refused** (red: left out by a check: the cleaning, PACo's, the Silex model's
   range; why on hover) or **Failed** (red: an error). A dispersion card
   has two beside its image: the image's and its curve's. A curve you picked by hand says
   **Picked by hand**: yours as you picked it, not judged. A curve you kept says **Beyond
   limits**, a model you inverted yourself its measures' badge, said on hover. Under it, by stage:
   - **Records**: the record's traces (**Normalization**: **By trace** or **Global**) and spectrum.
   - **Dispersion**: the image with its picks; for a passive window, its stacked correlations and
     f-k selection; **Pseudo-sections** (**Vertical axis**: **Frequency** or **Wavelength**).
   - **Seismic inversion**: the Vs profile and the curve fit (**Along**: **Frequency** or
     **Wavelength**), the folds **Model and sampling** and **Chains and marginals**, then along the
     profile the **Vs, uncertainty and interface sections** (**Depth informed**, **Lateral smoothing**)
     and the **Picked and modeled pseudo-sections**. **Model this section** begins a Modeling
     drawing over it: its **Name**, the **Section** **Raw** or **Smoothed** and one **Density**
     (kg/m³: the inversion does not tell it); the run's receivers and shots placed, the Drawing page
     opens it.
   - **Petrophysics**: the soil column (each layer's soil, thickness and N written in it) and its
     fit, then the **Soil type and coordination number (N) sections**, the
     **Shear modulus and Vs sections** and the **Picked and modeled pseudo-sections**.
5. To erase the run shown, click the bin ("Erase the run shown"), then **Erase the run** (or
   **Keep it**). It is erased for good, with its windows, picks, inversions and figures. The bin is
   not offered while the run is being computed, inverted or measured.

Results: this page reads `data/processing/`. It writes only what **Measure** saves in the run, and
erases a run on request.

## AI agent

Chat with PACo, PAC's assistant. It takes a profile through its processing with you, step by step:
at each step you choose among dispersion images, then you check the picks, and it inverts the profile
into a Vs section. It also lists profiles and runs, follows or stops a run, inverts a run's curves
into soils, and answers questions on MASW and on how to use PAC. Menu: Processing app, Automate
group.

### Set the model (once)

It needs a language model. Until one is set, the rest of PAC works as usual.

1. Click the agent's state beside **Conversations** (the model's name, or "Unavailable"): the
   **Agent settings** popup opens. It also opens by itself when PAC starts with the settings
   incomplete.
2. **Where the model is**: **A provider's API** (Claude, OpenAI, Gemini or Mistral, with your key)
   or **Your server** (any server speaking OpenAI's chat API: vLLM, Ollama, LM Studio, OpenRouter or
   a company's gateway).
3. With a provider, choose **Provider**, then give **Model** (the model's name) and **API key**
   (kept on this machine, never shown again; left empty, the key saved for that provider stays).
   With your server, give **Address** (its URL), **Model**, **API key (optional)** if the server
   asks for one, and **Context (optional)**, the tokens the model reads at once (empty: 16 384).
4. **Test the connection** makes one short call to the model and counts down the minute it may take.
   **Save** stores what changed: another model clears the conversations (their transcripts stay),
   the advanced settings keep them. It cannot be used while an answer runs, and reads "Current
   settings" when nothing changed. **Cancel** closes the popup.

### Change its advanced settings

**Advanced settings**, folded under the model in the same popup (closed, it says how many values
you changed), holds:
- **Workers**: the windows PACo computes at once, a core each. By default PACo's rule: the cores
  less one, no more than half the memory holds at 1 GB each. At most the cores PAC may use; a sign by
  the name cautions when the memory may run short.
- What each step's set tries: the windows a set shows along the profile (a profile holding fewer shows
  each once), the window lengths, shots, mutes, segments and thresholds.
- The images' frequencies and phase velocities: by default 0 to 100 Hz and 1 to 1000 m/s, the
  frequencies still cut to each profile's usable band.

Change a value; **Defaults**, or the arrow by a changed value's name, gives PACo's back. A change
applies to every profile, from what PACo runs next; a profile whose chat asked its own windows per set
keeps them. What the sets try and the images' ranges are in `data/settings/assistant_choices.yaml`.

### Talk to it

1. Type a request and press Enter (Shift+Enter: a new line), or click one of the suggested requests.
   A message sent while PACo answers is marked **Queued** and answered next.
2. The page lists each step PACo takes (done, under way or not done), with its progress for a run.
   **Stop** ends the answer and all it started; what finished is kept. Under each answer, the tokens
   the model read and wrote.
3. **Conversations** lists the earlier ones and **New conversation**; the bin beside one deletes it.
   The menu entry shows when PACo is answering and when a new answer is in.
4. If the page says "The AI agent is not available", it says why (a key the provider refuses, a
   model name it does not know, a server that does not answer). Click **Open the agent's settings**,
   fix it and test the connection, or click **Check again**.

### Process a profile

1. Ask, for example, "Process active_profile_1 in active mode", with any setting of yours (a window
   length in metres, a mute). PACo says what the cleaning left out and why, then asks the first
   step; a profile left unfinished goes on where it stood, and PACo says so. A step with a single
   choice is kept without asking.
2. Under its answer, click **Choose**. The page shows a row per choice of the step (window length,
   shots used, mute, stacking...), each row's dispersion images at places along the profile, left to
   right. **S**, **M** and **L** set their size. A grey hatched box: the row has no window at that
   place (past the profile's end, or no shot in its range). Before Segment selection, a set where the
   profile's threshold keeps no segment in some window is imaged with the step's next lower
   threshold, or none, and says so. A failed window's frame is hatched red and says why on hover.
   A picture whose window sits off its column (an even window length) names its own middle. A row
   that would change what the cleaning leaves out (a mute, say) says so under its name.
3. Click the clearest row, then **Send** (**Compute** on the step that computes the profile): it holds
   for the whole profile, and PACo asks the next step. To ask anything else (an earlier step again,
   other values, more places, a record the cleaning left out to keep), type it in **Remark** and
   click **Send**: a remark goes alone, in place of a row. A step kept, at the top, puts its way
   back in **Remark**. Values that do not fit the profile are
   refused, with what fits. A setting you give (a window length in metres, a mute) is yours: its
   step is kept without asking, and the page lists it. Ask that step again to choose it from the
   images.
4. After the last step, PACo computes and picks the profile, then checks each curve: it picks a window
   again where a check asks, marks what it finds and refuses what it cannot trust (the air wave,
   too few points, no curve, a ridge standing out nowhere). Click **Check the picks**. The page
   shows the picks along the profile, then every window's image with its curve, its marks on hover. A
   refused window starts left out. Click a window to leave it out, or to take it back; **All**
   and **None** take every window in, or leave every one out. Windows you left out by typing are
   marked already. **Pick by hand** opens it in a picking popup: lasso a
   ridge and pick it, or Auto-pick; ← → for the next windows. A curve you pick is yours, not
   judged. In **Remark**, you can also have a stretch picked again below a frequency ("pick 20 to
   40 m again below 30 Hz") or left out.
5. Click **Invert**. PACo inverts the profile alone, choosing each window's settings, and checks each
   model: it inverts again where a check asks, and leaves a model it cannot trust out of the profile's
   Vs section (inverted again by hand, it comes back). The session ends there: **See the models**,
   under the answer, opens the run in Processing's Visualization (**See the sections** after a
   petrophysical inversion). Each window's reasons are on its inversion card there, and the run card
   says what was done.

**Close** or Escape leaves the page as it was, with your row, marks and text; the button under
PACo's last answer opens it again while the step waits, even after other questions. In the picking
popup, Escape closes the popup alone. If PAC restarts
while a step waits, ask PACo to process the same profile again: it resumes at that step. To start
over, say so.

What the model's provider receives: your messages and the agent's answers, with PACo's instructions
to the model and what its tools give it (your profiles' and runs' names, settings and summaries, and
the pages of this guide it reads), never the images. Providers charge by use; with a provider's
API, check that this suits your data's rules.

When PAC is handed to other people, each should use an API key of their own: whoever runs PAC can
read its settings file, `data/settings/assistant.env`, where the key is kept.

Results: the runs PACo makes are ordinary runs in `data/processing/`, shown in Processing's
Visualization. A profile's steps, with their images, are in `data/processing/<profile>/assistant/`.
The settings are in `data/settings/assistant.env`; the conversations' transcripts are in
`data/settings/conversations`.

## Drawing

Draws a ground, places receivers and shots on its surface, and models a synthetic profile with
SPECFEM2D's full wave field: one shot gather per shot, kept as a profile. Menu: Modeling app,
Compute group.

1. In **Drawing**, choose **New drawing…** or one of yours. For a new one, give a **Name** (a folder
   name), choose **Begin from** (**A blank ground**, a file of `data/modeling`: a profile file gives
   the drawing and its profile, a grid or a section the background; or **A run's inverted section**:
   its **Profile** and **Run**, then the **Section** and **Density** as **Model this section** in
   Visualization asks them) and click **Begin the drawing**. Over a run's section, the section, its
   background, is `section.hdf5` in the drawing's folder, and the run's receivers and shots are
   placed.
2. The **Model** fields at the top of the side panel set the section: **x** and **to** (m along the
   profile) and **depth** (m). The tools run down the left of the section: Zoom, Select and move,
   Add points, Interface, Outline, Circle, Ellipse, Rectangle, Surface, Water table, Receivers and
   Shots, then a mesh button. A click selects a layer, an interface or a shape; a drag moves it, and a drag on the ground moves
   the view.
   **Shown**, on the section's head, paints it in **Vs**, **Vp** or **Density**, or its **Soils**
   (a soil drawing's first view); the pointer reads the value under it.
3. **Ground** tab. **Layers** are listed top first, the half-space last; the scissors split a layer,
   and the Interface tool splits one too. Each is **Elastic** (**Vs**, **Vp**, **ρ**) or **Soil**
   (**Soil type**, **N**, **Non-slipping fraction**); soils lie on top, elastic below. **Shapes**
   (drawn with Outline, Circle, Ellipse or Rectangle) lie over the layers. **Surface** is the
   ground's top, where receivers and shots stand. **Water table** saturates the soils under it, and
   soils need one: draw each with its tool, left to right, and press Enter to end it. **Q** under
   **Attenuation** (empty: elastic).
4. **Profile** tab. **Receivers**: **First at x**, **Spacing**, **Count**, then **Place the row** (or
   click with the receiver tool). **Shots**: **Placed** **By hand** (with the shot tool) or
   **By rule** (**A shot every** N receivers, **End shots**, **Between receivers**). **Records**:
   **Length** (s, to the last sample, as the processing pages say it), **Sampled at** (Hz), **The
   receivers record** (**Displacement**, **Velocity** or **Acceleration**). **Source**: **Function** (**Band (from onset)**, **Ricker**, **Ormsby**,
   **Klauder (sweep)**, **Sinusoid** or **From a file**: two columns, time in s and amplitude, `#`
   starts a comment) and its parameters. **Noise**: **Clean records**, or **Signal to noise** (dB),
   **Bursts**, **Spikes** and **Seed**.
5. **SPECFEM2D** tab. **The mesh**: **Meshing** (**Free-form** or **In rows**),
   **Points per wavelength**, **Time step**. **The domain's edges**: **Absorbed by** **C-PML**,
   **Stacey** or **Free** (free edges send waves back into the records). **Source mechanism**:
   **At the shot**, a **Vertical force**, a **Horizontal force** or an **Explosion**. The mesh
   button, or the M key, draws the chosen shot's mesh over the section.
6. **Checks** tab. Click **Check**: every shot's mesh is checked and, with SPECFEM2D, the time to
   model on the chosen cores is estimated. What fails comes first, then what warns, then what holds,
   each with what to change; a check names the shots it fails in (red on the section; click one to
   show its mesh). **Time to model** warns past an hour. After an edit the results stay, dimmed, until
   you check again. A Check is never needed to model the profile; while one runs, **Model** waits.
7. **Save** (Ctrl+S) writes the drawing; the badge says **Saved** or **Unsaved changes**. Undo and
   Redo are Ctrl+Z and Ctrl+Shift+Z. The bin erases the drawing once you confirm.
8. The bar at the foot reads "N shots to model" and says what is still missing
   (SPECFEM2D, two receivers, a shot, a water table for soils). **cores** are the cores SPECFEM2D's
   runs share: a run each, the last runs split over them with Open MPI. Click **Model**;
   **Stop** keeps the previous profile. Afterwards **Open in Visualization** or **Open on the Active
   page**.

Results: the drawing is kept in `data/modeling/<drawing>/`. Modeling the profile writes its records (one
per shot) and waves in that folder: a synthetic profile named as the drawing, which the processing
pages list with yours. Nothing is written into `data/records/`. Modeling's Visualization shows it.

## Modeling's Visualization

Shows a profile modeled on the Drawing page, from its own files: its model, meshes, shots and waves. Menu:
Modeling app, Review group (the page is named **Visualization**).

1. Choose the profile in **Profile**. With none modeled, the page says "No profile modeled yet": draw a
   ground and model its profile on the Drawing page.
2. The top card shows the profile from above, its shots and receivers, under the tabs **Model**,
   **Meshes**, **Shots** and **Waves**; the view fills the card under it. Click a shot's star to
   pick it; on **Model**, that opens its record in **Shots**.
3. **Model**: the ground as modeled. **Shown**: **Vs**, **Vp**, **Density** (when the profile holds it) or
   **Soils**.
4. **Meshes**: the mesh of the SPECFEM2D run that modeled the picked shot, with every shot of that run
   selected on the profile; the arrows, or ← and →, step from run to run. Your model's frame is solid;
   the mesh goes past it to leave room for the longest waves, and its absorbing layers or edges are
   marked and named in the legend.
5. **Shots**: the picked shot's record, its traces (**Normalization**: **By trace** or **Global**)
   and their spectrum; the arrows, or ← and →, step along the shots.
6. **Waves**: the picked shot's wave field over the section, frame by frame, with its record beside
   it. Play or pause, drag **Time**, and choose the **Speed** and the **Component** (**Vertical** or
   **Horizontal**). For a shot with no waves (a profile modeled before PAC kept them), the bar offers
   **Rerun this shot**: it runs that shot again for its waves and leaves the records as they are.
7. To erase the profile shown, click the bin ("Erase the profile shown"), then **Erase the profile** (or
   **Keep it**).

Results: this page reads the profile modeled on the Drawing page, in `data/modeling/<drawing>/`. Erasing a
profile removes its records and waves; its drawing stays on the Drawing page, and its runs in
Processing.
