# PAC — Passive and Active Computation of MASW

[![License: AGPL v3](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14808813.svg)](https://doi.org/10.5281/zenodo.14808813)

PAC is an app for processing **Multichannel Analysis of Surface Waves (MASW)** on linear arrays. It can handle both **passive** and **active** seismic data to automatically optimize and extract dispersion images, and it can apply cross-correlation to active data to sometimes improve dispersion retrieval quality. Dispersion curves can be semi-automatically picked on an interactive interface and then inverted into shear-wave velocity profiles.

PAC runs entirely **on your own computer**. You start it once, then use it through your web browser at a local address (`http://localhost:5173`). Nothing is uploaded anywhere — your data never leaves your machine.

## Features
- **Hybrid processing:** supports both passive and active MASW methods without needing source position information. Uses the package [sigpipe](https://github.com/JoseCunhaTeixeira/sigpipe), a signal processing Python pipeline.
- **Signal processing tools:** uses an automatic source detection algorithm combined with seismic interferometry.
- **Automated dispersion analysis:** extracts and visualizes dispersion images and curves.
- **Seismic inversion:** turns dispersion curves into shear-wave velocity profiles by Bayesian inversion (sigpipe). The number of layers is chosen by the data, or set by you; each model's dispersion curve is computed by sigpipe's compiled core (surf96, in Rust).
- **Petrophysical inversion:** computes soil profiles from dispersion data using the AI inversion model from [silex](https://github.com/JoseCunhaTeixeira/silex): the model bundled with sigpipe, or your site's own, imported on the page as a zip of its folder.
- **Modeling:** draw a ground (layers, shapes, soils), place receivers and shots, and model its records with SPECFEM2D.
- **User-friendly interface:** streamlined workflow with visualization capabilities.
- **Agent:** PACo, an AI assistant that takes a profile through its processing with you, step by step (you choose among dispersion images at each step, check the picks, and it inverts the profile), and answers in plain words about MASW or how to use PAC. It uses the language model you choose: a provider's API (Claude, OpenAI, Gemini, Mistral) or your own server. See [The agent](#the-agent).

## Overview
<img alt="Active computing: a profile's shots, receivers and MASW windows" src="docs/readme/active.png" />
<img alt="Dispersion picking: a window's dispersion image and its picked curve" src="docs/readme/picking.png" />
<img alt="Visualization: the profile's Vs, uncertainty and interface sections" src="docs/readme/inversion.png" />
<img alt="AI agent: PACo answering a question about the profile's inversion" src="docs/readme/agent.png" />
<img alt="Drawing: a ground drawn with its receivers and shots, ready to model" src="docs/readme/drawing.png" />
<img alt="Modeling's Visualization: a modeled shot's waves through the ground and its record" src="docs/readme/waves.png" />

## Running the app

### What you need
- **Docker** — a free tool that runs PAC in ready-made "containers", so you never have to install Python, Node, or any scientific library yourself. Get it from [docs.docker.com/get-docker](https://docs.docker.com/get-docker/): install **Docker Desktop** on Windows or macOS, or **Docker Engine** on Linux. Any recent install includes the Compose plugin PAC needs (the `docker compose` command — not the older standalone `docker-compose`).
- **A terminal** to type a few commands: the *Terminal* app on macOS or Linux, *PowerShell* on Windows (press the Start key and type "PowerShell").

To check everything is ready, open a terminal and run:
```sh
docker compose version
```
If a version number is printed, you're good to go. On Windows and macOS, keep the Docker Desktop application running whenever you use PAC.

### Which option should I pick?
- **Option 1 (recommended):** download ready-to-run PAC images. Fastest, and you never touch the source code.
- **Option 2:** download the source code and build the images yourself. Choose this only if you want to read or modify the code.

Both options give you the exact same app at http://localhost:5173.

### Option 1: Run the published docker images (recommended, no clone needed)
A backend image and a frontend image are built and published to GitHub Container Registry on every push to `main` once its tests pass, both together once each starts (the backend listing its Silex model), never over a newer commit's images ([`ghcr.io/josecunhateixeira/pac-backend`](https://github.com/JoseCunhaTeixeira/PAC/pkgs/container/pac-backend), [`ghcr.io/josecunhateixeira/pac-frontend`](https://github.com/JoseCunhaTeixeira/PAC/pkgs/container/pac-frontend)). Docker downloads and runs them for you — no source code needed. (Only the newest of each is kept, tagged `latest` and `sha-<short-sha>` by its commit.)

**Step 1 — Create a folder for PAC.** Pick any location you like (home folder, Documents, …). Inside it, PAC needs five data subfolders: `data/records` (where you'll put your seismic records), `data/processing` (where PAC writes its results), `data/modeling` (where the Modeling app keeps its drawings and the records it makes of them), `data/settings` (where the agent keeps its settings) and `data/silex_models` (where PAC keeps the Silex models you import).

On macOS or Linux:
```sh
# Creates a "pac" folder containing data/records, data/processing, data/modeling, data/settings and data/silex_models, then enters it.
mkdir -p pac/data/records pac/data/processing pac/data/modeling pac/data/settings pac/data/silex_models
cd pac
```
On Windows (PowerShell):
```powershell
mkdir pac\data\records, pac\data\processing, pac\data\modeling, pac\data\settings, pac\data\silex_models
cd pac
```
You can also create the same folders with Finder / File Explorer if you prefer — just make sure to open your terminal inside the `pac` folder afterwards, because the next commands must run from there.

**Step 2 — Download the Compose file into that folder.** `docker-compose.prod.yml` is a small text file that tells Docker which PAC images to run and how to connect them.

On macOS or Linux:
```sh
# Saves docker-compose.prod.yml into the current folder.
curl -O https://raw.githubusercontent.com/JoseCunhaTeixeira/PAC/main/docker-compose.prod.yml
```
On Windows (PowerShell):
```powershell
curl.exe -O https://raw.githubusercontent.com/JoseCunhaTeixeira/PAC/main/docker-compose.prod.yml
```
Alternatively, right-click [this link](https://raw.githubusercontent.com/JoseCunhaTeixeira/PAC/main/docker-compose.prod.yml), choose "Save link as…", and save the file into your `pac` folder.

**Step 3 — Start PAC.** Same command on every system:
```sh
# Downloads the two PAC images (first time only) and starts them in the background.
docker compose -f docker-compose.prod.yml up -d
```
What this does: `-f docker-compose.prod.yml` points Docker at the file you just downloaded, and `-d` runs PAC in the background so you get your terminal back. The first start downloads the images and can take a few minutes; after that it's nearly instant. PAC then keeps running (and even comes back automatically after a reboot) until you stop it in Step "Stop PAC" below.

**Step 4 — Open the app.** Go to http://localhost:5173 in your browser. Two test profiles, `test_active_profile` and `test_passive_profile`, are already there so you can try PAC immediately (see [Adding your own data](#adding-your-own-data)). If the page doesn't load right away, wait a moment and refresh — or see [Troubleshooting](#troubleshooting).

The Modeling app models its profiles with SPECFEM2D, which the published backend image holds, built for the CPU; for NVIDIA's GPUs, build the images from the source code ([SPECFEM2D in the image](#specfem2d-in-the-image)).

#### Everyday commands (optional)
None of these are needed just to use PAC — it keeps running by itself. Use them when you want to inspect, update, or stop the app. Always run them from inside your `pac` folder.

*Watch what PAC is doing (live logs):*
```sh
# Streams the logs of both services. Press Ctrl-C to stop watching
# (this does NOT stop PAC itself).
docker compose -f docker-compose.prod.yml logs -f
```

*Update PAC to the newest published version (run both, in this order):*
```sh
# 1. Download the newest images. Nothing restarts yet.
docker compose -f docker-compose.prod.yml pull

# 2. Restart only what changed, now using the new images.
docker compose -f docker-compose.prod.yml up -d
```
From a PAC that kept your data in `data/input` and `data/output`, follow [Moving to PAC's new folder names (once)](#moving-to-pacs-new-folder-names-once) instead.

*Stop PAC:*
```sh
# Stops and removes the containers. Your data/ folder is completely untouched,
# and the downloaded images stay cached — restart anytime with the Step 3 command.
docker compose -f docker-compose.prod.yml down
```

> **Note:** this setup assumes the browser and Docker run on the same machine — the published frontend image expects the backend at `http://localhost:8000`. To serve PAC from a remote server reached by its own domain/IP, use Option 2 and see [PAC on a server](#pac-on-a-server).

### Option 2: Build and run from the source code
Everything runs fully containerized here too (backend + frontend), with no local Python/Node setup required — the only extra requirement is **[Git](https://git-scm.com/downloads)** to download the source code. (No Git? On the [repository page](https://github.com/JoseCunhaTeixeira/PAC), click **Code → Download ZIP**, unzip it, and skip the `git clone` line below — but updating later then means re-downloading the ZIP instead of `git pull`.)

**Step 1 — Get the source code:**
```sh
# Downloads the full source code into a "PAC" folder and enters it.
git clone https://github.com/JoseCunhaTeixeira/PAC.git
cd PAC/
```

**Step 2 — Build and start PAC:**
```sh
# Builds the backend and frontend images from the source code, then starts
# them in the background. The first build takes several minutes; later
# builds reuse Docker's cache and are much faster.
docker compose up --build -d
```

Then open http://localhost:5173 in a browser. `data/records/`, `data/processing/` and `data/modeling/` are shared directly with your computer (bind-mounted from the host), so dropping a new profile folder into `data/records/` works exactly as in a native install, and the results in `data/processing/` and the drawings in `data/modeling/` persist across container restarts.

#### SPECFEM2D in the image
The backend's image builds SPECFEM2D, which the Modeling app models its profiles with, by sigpipe's command: by default, as the published image, the release sigpipe is tested on (v8.1.0) for the CPU, with Open MPI (a run shares the cores it is given; the backend's `shm_size` gives its processes the memory they share). To build it otherwise, before `docker compose up --build -d`:

- **Another release:** set `SPECFEM2D_VERSION` (a tag or a branch of SPECFEM2D's repository) and `SPECFEM2D_COMMIT` (the commit it is at, which the build checks) in `.env`. sigpipe warns that it is untested.
- **NVIDIA's GPUs:** with [NVIDIA's Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed, set `SPECFEM2D_CUDA` in `.env` to the GPU's generation, by its compute capability (`nvidia-smi --query-gpu=compute_cap --format=csv,noheader` prints it): `cuda12` from 9.0, `cuda11` from 8.0, `cuda10` from 7.5, `cuda9` from 7.0, `cuda8` from 6.0, `cuda7` from 5.2. Then add the CUDA override to each command, `docker compose -f docker-compose.yml -f docker-compose.cuda.yml up --build -d`: SPECFEM2D is built for that generation on NVIDIA's CUDA images. What a GPU runs: [SPECFEM2D](#specfem2d).
- **A build of your own:** its folder (`bin/xmeshfem2D` and `bin/xspecfem2D`) takes the place of the image's build, and nothing is compiled. It must run on the image's system: Debian stable, or Ubuntu 24.04 with the CUDA override. Name it in an override file of your own, `docker-compose.specfem2d.yml`:
  ```yaml
  services:
    backend:
      build:
        additional_contexts:
          specfem2d: /path/to/your/specfem2d
  ```
  and start PAC with `docker compose -f docker-compose.yml -f docker-compose.specfem2d.yml up --build -d` (with Docker alone, `docker build --build-context specfem2d=/path/to/your/specfem2d .`).

SPECFEM2D is free software under the GNU General Public License, version 3 or later: the backend's images, published or built, hold its programs, built from its source at [github.com/SPECFEM/specfem2d](https://github.com/SPECFEM/specfem2d), at the commit the image's `/opt/specfem2d/sigpipe-specfem2d.json` names (`docker run --rm --entrypoint cat ghcr.io/josecunhateixeira/pac-backend /opt/specfem2d/sigpipe-specfem2d.json` prints it), and modified: sigpipe's fix to its C-PML under attenuation (2026-12-20), the patch in sigpipe's [`build.sh`](https://github.com/JoseCunhaTeixeira/sigpipe/blob/main/src/sigpipe/algorithms/forward/waveform/fullwave/build.sh), which the image's sigpipe holds too, is applied to the source before it is built (the record's `"cpml_attenuation_fix": true` says so). The image's labels `specfem2d.license`, `specfem2d.source` and `specfem2d.modified` give its license, its repository and its change.

#### The Silex model in the image
The Petrophysical inversion page inverts with the Silex model sigpipe bundles, whose one home is [silex](https://github.com/JoseCunhaTeixeira/silex)'s `models/` (sigpipe's git holds no copy): the published image holds it. An image you build holds it when its build is given a silex checkout (`git clone https://github.com/JoseCunhaTeixeira/silex.git`), which sigpipe's command copies it from. Name the checkout in an override file of your own, `docker-compose.silex.yml`:
```yaml
services:
  backend:
    build:
      additional_contexts:
        silex: /path/to/your/silex
```
and start PAC with `docker compose -f docker-compose.yml -f docker-compose.silex.yml up --build -d` (beside the CUDA override, a `-f` each; with Docker alone, `docker build --build-context silex=/path/to/your/silex .`). Without it the image is built with no bundled model: the page lists the models you import.

#### Everyday commands (optional)
Run these from inside the `PAC` folder. Since it contains the default `docker-compose.yml`, no `-f` flag is needed here.

*Watch what PAC is doing (live logs):*
```sh
# Streams the logs of both services. Ctrl-C stops watching, not PAC.
docker compose logs -f
```

*Update after new commits are published (run both, in this order):*
```sh
# 1. Download the latest source code changes.
git pull

# 2. Rebuild the images from the updated code and restart only what changed.
docker compose up --build -d
```
From a PAC that kept your data in `data/input` and `data/output`, follow [Moving to PAC's new folder names (once)](#moving-to-pacs-new-folder-names-once) instead.

*Stop PAC:*
```sh
# Stops and removes the containers. data/ is untouched;
# restart anytime with the Step 2 command.
docker compose down
```

### PAC on a server
PAC can run on a server and be opened from other computers' browsers. With Option 2, before starting PAC, write the server's address into `.env`, in the `PAC` folder; replace `server` with the name or IP address the other computers reach it by:
```sh
echo "PAC_API_URL=http://server:8000" >> .env
echo "PAC_WEB_URL=http://server:5173" >> .env
```
Then start PAC with `docker compose up -d --build`, and open http://server:5173 from any computer of your network.

**Caution:** anyone who reaches the server's ports 5173 and 8000 can use PAC and its agent. Keep the server on a private network (or behind a VPN), and never open these ports to the internet.

### Adding your own data
PAC looks for your recordings in `data/records/` and writes its results to `data/processing/`, with **one folder per profile**:

- `data/`
    - `records/`: contains one folder per profile with your raw seismic records in any format ObsPy can read (e.g. SEG-2 `.dat` files)
        - `active_profile_1/`: one shot per seismic file, requires receiver **and** source positions
            - `file1.dat`
            - `file2.dat`
            - `receiver_positions.yaml`
            - `source_positions.yaml`
        - `passive_profile_2/`: passive recordings, only requires receiver positions
            - `file1.dat`
            - `file2.dat`
            - `receiver_positions.yaml`
    - `processing/`: contains one folder per profile with dispersion and inversion results, one folder per run (each time you compute a profile, named by its date and time in UTC, e.g. `20260926-101557-75d0`; the pages say your local time)
        - `active_profile_1/`
            - `20260926-101557-75d0/`: a run, with one `xmid_<position>` folder per window
        - `passive_profile_2/`
    - `modeling/`: the Modeling app's drawings, and the records each models, a profile too (see [Modeling](#modeling))

The Dispersion Picking, Seismic Inversion, Petrophysical Inversion and Visualization pages list the runs, the most recent first, and open on it. Results computed by earlier versions of PAC (straight in `processing/<profile>/`, or a run whose `run.json` this PAC does not read) are listed to be converted: nothing reads them until they are.

The **Visualization** page shows one run: who made it (**PACo**, or **User** on PAC's pages) and its **History** (when, where, who and what was done, PACo's steps or the profile computed, then your changes on PAC's pages); its settings; the profile, with its windows coloured by their checks at each stage (within limits green, beyond a limit orange, refused or failed red; a measure for information yellow in a card's Checks); and for the record or window you select what it ran with (a shot's trigger and mute, the mute drawn over its traces; a window's shots, band and velocity grid, and its segments and their selection on a passive profile), its image, picks, velocity model and soils, an inversion's and a soil column's measures against their limits, and why the assistant chose an inversion's bounds where it ran it. On the **Dispersion Picking** page, each curve says whether it was picked automatically or by hand. **Auto-pick rayleigh_0** picks the selected window's mode 0 on that window's own image as PACo does, up to the longest wavelength set beside the button, in window lengths (at least 1; empty by default: any), each frequency at the image's brightest peak along the ridge, as your lasso picks: it replaces the window's rayleigh_0, your other curves stay as they are. Nothing PAC replaces is deleted: it goes to the window's `replaced/` folder. The bin beside the run on the Visualization page erases it, once you confirm: its folder leaves `data/processing` for good, with its windows and all they hold (picks, inversions, figures); a run is not erased while it is computed, inverted or measured, nor while another program writes it, and one from an earlier PAC is converted first.

To process your own data, simply drop a profile folder like the above into `data/records/` — no restart needed. PAC's guide, which the agent reads, says the same in its [Your data](src/pac/guide.md#your-data) section.

**About the test profiles:** an empty `data/records` (a freshly created folder, as in Option 1) gets seeded on first start with two test profiles, so there's something to try immediately: `test_active_profile` (25 shots on 96 receivers) and `test_passive_profile` (10 records of ambient noise on the same receivers), light copies of real profiles. A `data/records` that already has content — your own profile folders, or the test profiles committed with the source code in Option 2 — is left untouched; add your own profile folders alongside or instead of the test profiles.

**About your results:** they are written to `data/processing` on your computer, so stopping or removing the containers keeps them.

### Moving to PAC's new folder names (once)
PAC keeps your records in `data/records` (`data/input` before), its results in `data/processing` (`data/output` before) and the Modeling app's drawings in `data/modeling`, and reads no other folder: a PAC folder from before moves once, from inside it (`pac` with Option 1, `PAC` with Option 2 or without Docker). Until then, the backend's image does not start where an older Compose file mounts the old folders.

1. Stop PAC: `docker compose -f docker-compose.prod.yml down` (Option 1), `docker compose down` (Option 2), or the backend you started (without Docker).
2. Get the new PAC: download `docker-compose.prod.yml` again (Option 1's Step 2), or `git pull` (Option 2 and without Docker), before the move: git moves the test profiles into `data/records` itself.
3. Move what `data/input` and `data/output` hold into `data/records` and `data/processing`, remove the emptied old folders and make `data/modeling`. On macOS or Linux:
   ```sh
   mkdir -p data/records data/processing data/modeling
   find data/input -mindepth 1 -maxdepth 1 -exec mv -n {} data/records/ \;
   find data/output -mindepth 1 -maxdepth 1 -exec mv -n {} data/processing/ \;
   rmdir data/input data/output   # refused where an entry stayed: one of its name was there already
   ```
   On Windows (PowerShell):
   ```powershell
   mkdir -Force data\records, data\processing, data\modeling
   Get-ChildItem -Force data\input | Move-Item -Destination data\records
   Get-ChildItem -Force data\output | Move-Item -Destination data\processing
   (Get-Item data\input).Delete(); (Get-Item data\output).Delete()   # refused where an entry stayed
   ```
4. Start PAC: `docker compose -f docker-compose.prod.yml pull`, then `docker compose -f docker-compose.prod.yml up -d` (Option 1); `docker compose up --build -d` (Option 2); or `uv sync`, then the backend as before (without Docker).

### Troubleshooting
- **`'docker' is not recognized` / `docker: command not found`** — Docker isn't installed, or the terminal was opened before installing it. Install [Docker](https://docs.docker.com/get-docker/), then open a **new** terminal and try again.
- **`Cannot connect to the Docker daemon` / `error during connect`** — Docker isn't running. Start the Docker Desktop application and wait for it to finish loading, then retry.
- **`permission denied ... docker.sock` (Linux)** — your user can't talk to Docker yet. Either prefix commands with `sudo`, or (better) [add your user to the `docker` group](https://docs.docker.com/engine/install/linux-postinstall/) and log out/in once.
- **`port is already allocated` / `address already in use`** — another program is already using port 5173 or 8000. Close it, or edit the Compose file and change the number on the **left** side of the colon under `ports:` (e.g. `5174:...`), then open that port in the browser instead.
- **The page won't load right after starting** — the very first start can take a few minutes while images are downloaded or built. Watch the progress with the *live logs* command above, then refresh the browser.

## Modeling

The **Modeling** app's **Drawing** page draws a ground and models on it a seismic profile by SPECFEM2D's full wave field: shot gathers along a straight line of receivers, a synthetic profile kept with its drawing. PAC's processing pages list, read and compute it as any of yours, on a ground you know. Its **Visualization** page shows the profiles modeled: their model, their meshes, their shots and their waves.

### The drawings

The drawings are kept in `data/modeling/`, a folder each, beside the files a drawing can begin from:

- `data/modeling/`
    - `my_drawing/`: a drawing
        - `drawing.json`: the drawing: its model (its span, depth and cells), its interfaces and layers or its background, its shapes, its surface and its water table
        - `profile.yaml`: its profile's file (below), the drawing its ground
        - `wavelet.txt`: the source's wavelet, where it is a file of your own (its suffix yours)
        - `section.hdf5`: its background where it was begun over a run's inverted section (below): the section's Vs and Vp, and the one density given
        - `shot_mesh/shot<n>/`: the chosen shot's mesh and model files, as SPECFEM2D reads them, written by **Save** to check it before the profile is modeled (none until the profile places its receivers and a shot)
        - `records/`: the records modeled for its profile (below), a synthetic profile named as the drawing
        - `wavefields/`: the waves of its profile's SPECFEM2D runs, kept when the profile is modeled ([Visualization](#visualization)): `<run>.hdf5` a run's, named as its mesh, and `shots.json`, which run's each shot's are
    - `my_profile.yaml`: a profile's file a drawing can begin from; a grid (`.hdf5`) or a section of columns (`.json`) too

A drawing names files of `data/modeling/` alone (what it begins from, its background, its wavelet's file), as the page may reach PAC over the network: a file elsewhere, by its path or up out of the folder, is refused; move it into the folder.

A new drawing begins blank: one half-space (Vs 400 m/s, Vp 800 m/s, 2_000 kg/m³), 100 m from x = 0 and 25 m deep on cells 0.5 m across and 0.25 m down, under a new profile that places no receiver nor shot yet (the file below). Or it begins from one of these files: a profile's file gives its profile and its ground (a column's layers as layers, their bases the interfaces; a grid or a section as the background; a drawing as it is; a ground that changes along the profile is refused: begin from its grid or section); a grid or a section gives the background, under a new profile. Begun from a profile, the model spans its receivers, its shots and a tenth of the profile's length past them, half the profile's length deep (half again the deepest interface at least), on cells half a receiver spacing across and a quarter down; over a grid or a section, the ground's own span and depth too. Its fields change it.

A drawing also begins over a run's inverted section, from Processing's **Visualization** (**Model this section**, under the inversion's sections) or the Drawing page (**Begin from**: **A run's inverted section**, then its profile and run): the section raw (a column per window) or smoothed along the profile, its Vp each window's inverted one (its Vs times the inversion's Vp/Vs), one density you give in every cell (an inversion does not tell it), its surface along the section's ground; its profile placed as the run's profile stands (its receivers, its shots, its records' length and sampling).

### Drawing a ground

- **The model**, its fields atop the panel: where it begins and ends along the profile, how deep it goes and its cells. The section draws its frame and paints outside it only the ground the chosen shot's run computes there, faded: past the model's sides its end columns, under its bottom what lies under its shapes. The cells paint the picture alone, the mesh and the profile's truth following the curves themselves.
- **Layers**, listed top first, parted by **interfaces**: an interface drawn across the model splits the layer it crosses, and lies no higher than the one above it (where drawn higher, on it). The last layer is the half-space, never removed. ✂ splits a layer at its middle where it is thickest; an interface's ✕ merges the layer under it into the one over it. Each layer's values are on its row: elastic (its Vs, its Vp above Vs·√2, its density) or a soil (its type, N and the share of its contacts that do not slip, its grains and pores folded; its velocities and density from sigpipe's rock physics). Soils lie on top, elastic below: the rock physics weighs a soil by the soils over it, so a layer's menu offers no soil under an elastic layer, nor elastic over a soil, and anything elastic over a soil (a shape too) is refused, with where.
- **Shapes** over the layers: an outline (three points at least), a circle, an ellipse or a rectangle, valued as a layer; the first listed on top. A shape hides what it covers, the interfaces under it neither drawn nor meshed there.
- A click selects a layer, an interface or a shape, a drag moves it; the point tool adds a point to the selected curve and a right click removes one. The hand pans, the zoom tool zooms to a box and the wheel zooms; Ctrl+Z undoes, Ctrl+Shift+Z redoes. **M** draws the chosen shot's mesh over the section, its absorbing layers lighter.
- **The surface** is the ground's top (none drawn, the section's top), the cells above it air. **The water table** is the soils' only (an elastic layer or shape is dry): it lies under the surface and slopes 1 in 4 at most. It may lie under the soils, setting how wet they are over it: it is drawn solid in the soils, dashed under them. Each is drawn with its tool: clicks place its points, Enter ends it, Escape drops it.
- **The receivers and the shots**: none at first. The receivers are placed with their tool or as a row (its first x, spacing and count); the shots by hand with their tool, or by rule: one every so many receivers (none: the end shots alone), between receivers or at them, and an end shot so many receiver spacings out past each end (half a spacing less between receivers; left empty, drawn from 1 to 10 by the profile's seed). They stand on the surface, the only place PAC puts them: a profile's file giving them depths is refused.
- **Q**, the ground's quality factor: the shear one of every layer (SPECFEM2D's standard linear solids make it at 10 Hz). Left empty, the profile is elastic.
- **The source**, the profile's wavelet, plotted with its band: a band, a Ricker, an Ormsby, a Klauder, a sinusoid, or a file of your own (two columns, time in s and amplitude, a sample a line, its time zero at t = 0), kept in the drawing's folder once sigpipe reads it.
- **The domain's edges**, its sides and bottom: absorbed by C-PML or Stacey's boundaries, or free, the waves reflected off them back into the records.
- **The checks** (the **Checks** tab): every cell under the surface holds ground; every shot's run, meshed as SPECFEM2D runs it, holds 5 points per wavelength at least at the wavelet's top frequency, no folded or degenerate element, a time step under its stable limit and absorbing layers 4 elements thick at least (free edges warn); with SPECFEM2D, the modeling is timed on the cores chosen (it warns past an hour). The section draws where the chosen shot's runs are meshed, down to their bottom: their outline, their absorbing layers (C-PML's hatched, Stacey's edges marked) and the ground they compute past the model; zoomed out, it takes them in whole.

A refusal says why, in red. **Save**, beside the bin, writes the drawing, its profile's file and the chosen shot's mesh into its folder, each file whole in place of its own, and writes nothing while a cell under the surface holds no ground. The checks, the shot's domain and mesh, and the modeling wait for the profile's receivers and a shot; until then **Save** writes no mesh. The bin beside the drawing erases it, once you confirm: its folder leaves `data/modeling` for good, with its profile's records and their waves; its runs stay in `data/processing`, each erased on the Visualization page. A drawing is not erased while its profile is modeled or checked, its records processed or a shot of it rerun for its waves.

### Modeling the profile

**Model** saves the drawing and models its profile in a PAC job, one at a time with PAC's other jobs (queued behind the one running): its progress the SPECFEM2D runs done, stopped at will. It runs on the **cores** set beside it (by default PACo's rule: the cores less one, within half the memory): a run a core, and with an Open MPI build of SPECFEM2D the last runs split over the cores left free. **Check**, in the Checks tab, saves the drawing, then meshes and checks every shot's run on these cores and times the modeling, each run tried for a few hundred SPECFEM2D steps (without SPECFEM2D, the checks alone, untimed), in a PAC job of its own. What fails comes first, then what warns, each naming its shots (red on the section; a click shows a shot's mesh) and what to change. The results stay, dimmed, once the drawing or the cores change (an undo or the page opened again brings them back); a modeled profile drops their time. A Check is never needed to model the profile. The profile's records, a synthetic profile named as the drawing, are the drawing's `records/`:

- `1.mseed`, `2.mseed`, ...: a record a shot, a trace a receiver from time 0 (the ground's vertical motion, downward positive, in metres, m/s or m/s²), with `receiver_positions.yaml` and `source_positions.yaml`;
- `profile.yaml` (the profile's file, every key written: it models the profile again), `drawn.json` (what the profile drew: each shot's record, position and time, each bad trace) and `model/` (a copy of each file `profile.yaml` names): the folder moves anywhere;
- `meshes/`: each SPECFEM2D run's mesh itself (`.hdf5`, sigpipe's `MeshedRun`, which the Visualization page draws), a picture of it (`.png`) and Gmsh's file (`.msh`).

A profile is modeled into the same records every time, bit for bit, on any number of cores. Each SPECFEM2D run also keeps its waves, 60 frames of the ground's motion over the section, for the Visualization page (`wavefields/`, above): no slower to model (library_023's one run took 644 s with its waves, 669 s without, the runs' own spread) and 20 MB a run on disk at most (library_023's: 3.4 MB). Modeled again, its new records and their waves replace those modeled before once they are modeled: a modeling stopped or failed leaves those as they were. Nothing is written into `data/records/`: a drawing is never begun under the name of a profile of yours, and a name a profile of yours and a drawing's records both hold is refused by the processing pages until one is renamed. Open the profile on the **Active** page, as any profile.

### Visualization

The **Visualization** page shows a modeled profile from its `records/` alone, as it was modeled: the drawing edited since changes nothing there until the profile is modeled again. It is laid out as Processing's Visualization lays out a run: the views' tabs over the profile from above in one card (its shots and receivers; a click on a star picks that shot, on the model's tab opening its record), the view in its own card under it, its title and the arrows (and ← →) stepping along the profile.

- **Its model**: the drawing's layers, shapes and curves (a soil layer or shape by its soil, the water table), the Vs, Vp and density of the grid it paints, each pictured with its range, and the receivers and the shots where they stand.
- **Its meshes**: the mesh of the SPECFEM2D run that modeled the picked shot, every shot that run models selected on the profile, stepped from run to run: drawn as the Drawing page draws a shot's domain: your model's frame solid, its elements in it by their Vs and the ground its run computes past your model faded, the mesh's outer edge dashed, its C-PML hatched or Stacey's edges marked, each named in the legend; the shots it models (its source ringed) and the profile's receivers. An info box says why the mesh goes past your model (room for the longest waves) and what its edges do. A profile modeled by code on a ground the same all along, a column under C-PML or spun about its shots (axisymmetric), is run once for every shot at one depth (**Every shot**): its mesh is drawn at the first shot, every shot on it, a spun run's on both sides of the shot. The hand and the zoom as the model's; the place and the Vs under the pointer. A profile modeled before PAC kept its runs' meshes says so: modeled again, it holds them. Each run's files lie in the profile's `meshes/` (Gmsh's opens with `gmsh <file>`).
- **Its shots**: the picked shot's record as modeled, its traces and their spectrum along the profile and zoomed along it together, the title saying where the shot stands.
- **Its waves**: the picked shot's, kept when the profile was modeled: 60 frames of the ground's motion (vertical and along the profile, in the records' quantity) over the section, its record's traces beside them, a line across them at the frame's time. A run's waves are kept once for every shot it models (a profile modeled by code on a ground the same all along: one run, every shot), over what its shots show of the model's frame, as finely as one shot's (20_000 grid points at most over the frame), scaled to their 99th percentile; each shot's are played at its own place and its time in its record. The page plays them a frame at a time, each up to about 2 MB (library_023's: 0.32 MB, answered in about 5 ms). A profile modeled before PAC kept its waves says so, each shot marked *no waves*: **Rerun this shot** models the shot again by its SPECFEM2D run, alone, in a PAC job (one at a time with PAC's other jobs, stopped at will), its waves kept for every shot that run models, the profile's records as they are.

### SPECFEM2D

The backend's image holds it ([SPECFEM2D in the image](#specfem2d-in-the-image)); without Docker, sigpipe's command installs it ([For developers](#for-developers-without-docker)). Each shot is run as a section (plane strain), the one geometry PAC runs. A CUDA build runs only runs without C-PML (`absorbing_boundary: stacey`, Stacey's boundaries, or `none`, free edges) on the GPU, C-PML's on the CPU. `SIGPIPE_SPECFEM2D` names the folder of a build of your own (its `xmeshfem2D` and `xspecfem2D`). The runs are kept in `SIGPIPE_SPECFEM2D_CACHE` (by default `~/.cache/sigpipe/specfem2d`; in the image `/tmp/sigpipe/specfem2d`, kept for the container's life), read again rather than run, with the frames SPECFEM2D wrote of their waves (library_023's run: 14 MB; 2 GiB of them at most, the runs least recently read dropped first). Without SPECFEM2D, the page still draws, checks and saves, and says how to install it. sigpipe's [SPECFEM2D guide](https://github.com/JoseCunhaTeixeira/sigpipe/blob/main/docs/specfem2d.md) says its two geometries (the other, a run spun about its shot, by code alone) and what its settings do.

### The profile's file

A profile's file is sigpipe's `ProfileDescription`, each key and what it does said in sigpipe's [SPECFEM2D guide](https://github.com/JoseCunhaTeixeira/sigpipe/blob/main/docs/specfem2d.md#a-profile-from-its-file), which a test holds to the code. A new drawing's profile is `src/pac/presets/new_profile.yaml`: its ground the drawing (`drawing.json` beside it), Q 30, no receiver nor shot placed yet, 1.5 s at 1 kHz, a blow's band from 4 to 80 Hz, white noise 20 dB under the waves, plane strain with C-PML edges. The Drawing page takes a profile in plane strain alone: a profile's file spun about its shots (`geometry: axisymmetric`) is refused, said why.

## The agent

The agent, **PACo**, processes your profiles with you and answers your questions on MASW and on how to use PAC, in plain words. Asked to process a profile, it takes the profile step by step, in the order of the processing page's settings: at each step it shows a set of dispersion images, a row per choice (the window length, the shots used, the mute, the stacking...), each row imaged at places along the profile, and you keep the clearest row for the whole profile; a step with one choice, or one whose setting you gave (in your first request too), is kept without asking. It then computes and picks the profile, and shows every window's picks: you leave windows out or pick them by hand in a popup, then it inverts the profile alone, each window's settings chosen with their reasons. If PAC restarts while a step waits, asking for the same profile again resumes its session at that step. Asked how a page of PAC works, it reads the page's section of [PAC's guide](src/pac/guide.md) first. Its runs show on the Visualization page as any other. On request, it inverts a run's curves into soils with the Silex model covering the most of them, unless you name one; the Petrophysical inversion page starts from that model too, until you choose another.

It needs a language model, which you choose in its settings (below): a provider's API (Claude, OpenAI, Gemini or Mistral, with your key), or your own server, any server speaking OpenAI's chat API (vLLM, Ollama, LM Studio, OpenRouter, a company's gateway). Running a model server is up to you: see its own documentation. Until a model is set, the rest of PAC works as usual.

### Talk to the agent

Open the **AI agent** page, type your request and press Enter, for example:
- *Process active_profile_1 in active mode*
- *How do I choose the window length of an active profile?*
- *How do I pick a dispersion curve by hand?*

When PACo asks a step, a button under its answer (**Choose**, or **Check the picks**) opens the choosing page; **Send** sends the row you clicked (**Compute** where it computes the profile), **Invert** the windows you left out, and a **Remark** you type goes alone, in place of either (an earlier step again, other values, more places). The workers PACo's jobs take (by default PACo's rule: the cores less one, within half the memory at 1 GB each), what each set tries (the windows per set, window lengths, shots, mutes, segments, thresholds) and the images' frequencies and phase velocities (the frequencies still cut to each profile's usable band) are in the settings popup, folded under **Advanced settings**: change a value there, from what PACo runs next; **Defaults**, or a changed value's arrow, gives PACo's back. What the sets try and the images' ranges are saved in `data/settings/assistant_choices.yaml`, PACo's values commented out; the workers beside the model's settings. PACo checks every curve and model it makes: it marks what it finds and leaves out what it cannot trust; Visualization shows its checks, and a run of PACo's says what was done and why these settings. A message sent while PACo answers waits, marked *Queued*, and is answered next. Under each answer, the tokens the model read and wrote for it; the list of conversations gives each one's total. The AI agent entry of the menu shows when it is answering, and when a new answer is in.

### The agent's settings

On the **AI agent** page, a click on the agent's state (its model, beside **Conversations**) opens its settings in a popup. The popup also opens by itself when PAC starts while the settings are incomplete, as when `.env` gives none. Nothing is chosen for you: the popup shows what you saved, or what `.env` sets.

The model is in one of two places: *a provider's API* (Claude, OpenAI, Gemini or Mistral: the model's name and your key), or *your server*, any server speaking OpenAI's chat API (vLLM, Ollama, LM Studio, OpenRouter, a company's gateway: its address, the model's name, its context). **Test the connection** makes one short call to the model, and counts down the minute it may take. Each time the **AI agent** page opens, PAC checks the model without calling it, at no token's cost: that your server answers, or that the provider still takes your key and knows the model's name. A key revoked since you saved it shows the agent unavailable, with the provider's reason.

The popup keeps its settings in `data/settings/assistant.env`, the API key with them, readable by you alone (never share or commit it), and applies them over `.env`'s. Whoever runs PAC can read that file: when you hand PAC to others, let each one use a key of their own (or one with a spending limit), not yours. The settings cannot change while an answer runs: let it finish, or stop it. Saving another model clears the conversations (their transcripts stay in `data/settings/conversations`), and your next message starts a new one with it; saving the advanced settings alone keeps them. Unchanged settings cannot be saved: the button then reads *Current settings*.

### What the model's provider receives

Your messages to the agent and its answers, with PACo's instructions to the model and what its tools give it: your profiles' and runs' names, settings and summaries, and the pages of PAC's guide it reads; never the images. With a provider's API, check that this suits your data's rules. Providers charge by use: each answer shows the tokens it took.

### If something goes wrong

| What you see | What to do |
|---|---|
| *The agent is not available: ...* | The message says what is wrong: a key the provider refuses (revoked or mistyped), a model's name it does not know, a server that does not answer. Open its settings (a click on its state, beside **Conversations**), fix it, and **Test the connection**. |
| The settings popup opens at every start | The settings are incomplete: choose a model, and save. |

### For developers (without Docker)
You need [Git](https://git-scm.com/downloads), Python 3.14, [uv](https://docs.astral.sh/uv/) and, for the web app, [Node.js](https://nodejs.org/) 22:
```sh
git clone https://github.com/JoseCunhaTeixeira/PAC.git
cd PAC
uv sync                                              # PAC, its dev tools, its agent (PACo) and sigpipe, both from GitHub
uv run python -m sigpipe.silex bundle /path/to/your/silex   # the Silex model sigpipe bundles, from a silex checkout, once on this machine
uv run uvicorn pac.api.main:app --host 127.0.0.1 --port 8000
```
and the web app with `npm install && npm run dev` in `frontend/`. A clone that kept your data in `data/input` and `data/output` moves it once: [Moving to PAC's new folder names (once)](#moving-to-pacs-new-folder-names-once). On Linux, `uv sync` takes torch from PyTorch's CPU index (`[tool.uv.sources]` in `pyproject.toml`): PAC runs sigpipe's Silex model on the CPU (it sets `KERAS_TORCH_DEVICE=cpu` where it is not set), and PyPI's CUDA build would add 4 GB of libraries nobody uses.

sigpipe's git holds no copy of the Silex model it bundles: its command copies it from a silex checkout (`git clone https://github.com/JoseCunhaTeixeira/silex.git`) into `~/.local/share/sigpipe/silex`, once on a machine, where sigpipe finds it whatever `uv sync` reinstalls. Without it the Petrophysical inversion page lists the models you import, and the tests stop at once, saying how to get it.

The Modeling app models its profiles with SPECFEM2D, which sigpipe's command builds, by default its tested release (v8.1.0; the command's options in sigpipe's README):
```sh
uv run python -m sigpipe.specfem2d install   # built on this system (with Open MPI where installed); --cuda: for NVIDIA's GPU
uv run python -m sigpipe.specfem2d check     # where it is found, its release, CPU or GPU, with MPI or not
```

Set the agent's model in its settings popup, or in a `.env` file in the `PAC` folder, which the backend reads when started from there (`PACO_LLM_PROVIDER`, `PACO_LLM_MODEL`, `PACO_LLM_API_KEY` or `PACO_LLM_BASE_URL`, `PACO_LLM_CONTEXT`); the popup's settings win.

`uv run pre-commit install` makes each commit run ruff, pyright and the web app's checks; CI runs them too, with the tests (`uv run pytest`, `npm test` in `frontend/`).

## License
Copyright (c) 2026 J. Cunha Teixeira. This project is under the GNU Affero General Public License v3.0 or later (see `LICENSE`).
Please cite as:
> Cunha Teixeira, J. (2025). PAC - Passive and Active Computation of MASW. Zenodo. doi:[10.5281/zenodo.14808813](https://doi.org/10.5281/zenodo.14808813)


## Acknowledgments
This work was developed with contributions from the geophysics research community. Special thanks to open-source developers for their invaluable tools.
The algorithms are based on the PhD thesis of José Cunha Teixeira, funded by a cooperation between Sorbonne University, Mines Paris - PSL, SNCF Réseau, and the European Union's Horizon Europe research and innovation program under Grant Agreement No 101101966.
Please refer to:
> Cunha Teixeira, J., Bodet, L., Dangeard, M., Gesret, A., Hallier, A., Rivière, A., Burzawa, A., Cárdenas Chapellín, J. J., Fonda, M., Sanchez Gonzalez, R., Dhemaied, A., & Boisson Gaboriau, J. (2025). Nondestructive testing of railway embankments by measuring multi-modal dispersion of surface waves induced by high-speed trains with linear geophone arrays. *Seismica*, *4*(1). doi:[10.26443/seismica.v4i1.1150](https://doi.org/10.26443/seismica.v4i1.1150)

> Cunha Teixeira, J., Bodet, L., Rivière, A., Solazzi, S. G., Hallier, A., Gesret, A., El Janyani, S., Dangeard, M., Dhemaied, A., & Boisson Gaboriau, J. (2025). Neural Machine Translation of Seismic Ambient Noise for Soil Nature and Water Saturation Characterization. *Geophysical Research Letters*, *52*(13), e2025GL114852. doi:[10.1029/2025GL114852](https://doi.org/10.1029/2025GL114852)
