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
- **User-friendly interface:** streamlined workflow with visualization capabilities.
- **Agent:** PACo, an AI assistant you ask in plain words about MASW and PAC. It uses the language model you choose: a provider's API (Claude, OpenAI, Gemini, Mistral) or your own server. See [The agent](#the-agent).

## Overview
<img width="1643" height="1738" alt="pac-home" src="https://github.com/user-attachments/assets/c060f45f-52aa-4c34-a6b5-7689c2f9b046" />
<img width="1641" height="1740" alt="pac-visu" src="https://github.com/user-attachments/assets/0f791ee5-b1af-4260-982a-3f644b9b7ae1" />
<img width="1672" height="735" alt="pac-agent" src="https://github.com/user-attachments/assets/d80f84a2-fec0-4d74-b6a8-181ef914b10b" />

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
A backend image and a frontend image are built and published to GitHub Container Registry on every push to `main` ([`ghcr.io/josecunhateixeira/pac-backend`](https://github.com/JoseCunhaTeixeira/PAC/pkgs/container/pac-backend), [`ghcr.io/josecunhateixeira/pac-frontend`](https://github.com/JoseCunhaTeixeira/PAC/pkgs/container/pac-frontend)). Docker downloads and runs them for you — no source code needed. (Every commit is also tagged `sha-<short-sha>`, to pin a version.)

**Step 1 — Create a folder for PAC.** Pick any location you like (home folder, Documents, …). Inside it, PAC needs five data subfolders: `data/records` (where you'll put your seismic records), `data/processing` (where PAC writes its results), `data/modeling` (where the Modeling page keeps its drawings and the records it makes of them), `data/settings` (where the agent keeps its settings) and `data/silex_models` (where PAC keeps the Silex models you import).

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

The Modeling page makes its lines with SPECFEM2D, which the published backend image holds, built for the CPU; for NVIDIA's GPUs, build the images from the source code ([SPECFEM2D in the image](#specfem2d-in-the-image)).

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
The backend's image builds SPECFEM2D, which the Modeling page makes its lines with, by sigpipe's command: by default, as the published image, the release sigpipe is tested on (v8.1.0) for the CPU. To build it otherwise, before `docker compose up --build -d`:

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

SPECFEM2D is free software under the GNU General Public License, version 3 or later: the backend's images, published or built, hold its programs, built from its source at [github.com/SPECFEM/specfem2d](https://github.com/SPECFEM/specfem2d), at the commit the image's `/opt/specfem2d/sigpipe-specfem2d.json` names (`docker run --rm --entrypoint cat ghcr.io/josecunhateixeira/pac-backend /opt/specfem2d/sigpipe-specfem2d.json` prints it); the image's labels `specfem2d.license` and `specfem2d.source` give its license and its repository.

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
    - `processing/`: contains one folder per profile with dispersion and inversion results, one folder per run (each time you compute a profile, named by its date and time, e.g. `20260926-101557-75d0`)
        - `active_profile_1/`
            - `20260926-101557-75d0/`: a run, with one `xmid_<position>` folder per window
        - `passive_profile_2/`
    - `modeling/`: the Modeling page's drawings, the records each makes a profile too (see [Modeling](#modeling))

The Dispersion Picking, Seismic Inversion, Petrophysical Inversion and Visualization pages list the runs, the most recent first, and open on it. Results computed by earlier versions of PAC (straight in `processing/<profile>/`, or a run whose `run.json` this PAC does not read) are listed to be converted: nothing reads them until they are.

The **Visualization** page shows one run: its settings, each with who set it (you, or the preset's default); the line with its windows coloured by their measures against their limits at each stage; and for the window you select its image, picks, velocity model and soils, with their measures and limits. On the **Dispersion Picking** page, each curve says whether it was picked automatically or by hand. Nothing PAC replaces is deleted: it goes to the window's `replaced/` folder.

To process your own data, simply drop a profile folder like the above into `data/records/` — no restart needed.

**About the test profiles:** an empty `data/records` (a freshly created folder, as in Option 1) gets seeded on first start with two test profiles, so there's something to try immediately: `test_active_profile` (25 shots on 96 receivers) and `test_passive_profile` (10 records of ambient noise on the same receivers), light copies of real lines. A `data/records` that already has content — your own profile folders, or the test profiles committed with the source code in Option 2 — is left untouched; add your own profile folders alongside or instead of the test profiles.

**About your results:** they are written to `data/processing` on your computer, so stopping or removing the containers keeps them.

### Moving to PAC's new folder names (once)
PAC keeps your records in `data/records` (`data/input` before), its results in `data/processing` (`data/output` before) and the Modeling page's drawings in `data/modeling`, and reads no other folder: a PAC folder from before moves once, from inside it (`pac` with Option 1, `PAC` with Option 2 or without Docker). Until then, the backend's image does not start where an older Compose file mounts the old folders.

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

The **Modeling** app's **Computing** page draws a ground and makes on it a seismic line by SPECFEM2D's full wave field: shot gathers along a straight line of receivers, a synthetic profile kept with its drawing. PAC's processing pages list, read and compute it as any of yours, on a ground you know. Its **Visualization** page shows the lines made: their model, their meshes and their shots' waves.

### The drawings

The drawings are kept in `data/modeling/`, a folder each, beside the files a drawing can begin from:

- `data/modeling/`
    - `my_drawing/`: a drawing
        - `drawing.json`: the drawing: its section, its background, its regions, its surface and its water table
        - `line.yaml`: its line's file (below), the drawing its ground
        - `wavelet.txt`: the source's wavelet, where it is a file of your own (its suffix yours)
        - `mesh/shot<n>/`: the chosen shot's mesh and model files, as SPECFEM2D reads them
        - `records/`: the records made of its line (below), a synthetic profile named as the drawing
        - `wavefields/<shot>/view.hdf5`: a shot's waves watched ([Visualization](#visualization)), `<shot>` its record's name without its suffix
    - `my_line.yaml`: a line's file a drawing can begin from; a grid (`.hdf5`) or a section of columns (`.json`) too

A drawing names files of `data/modeling/` alone (what it begins from, its background, its wavelet's file), as the page may reach PAC over the network: a file elsewhere, by its path or up out of the folder, is refused; move it into the folder.

A new drawing begins blank, one layer down to the section's bottom (Vs 400 m/s, Vp 800 m/s, 2_000 kg/m³) under a new line (24 receivers 2 m apart, a shot at each end: the file below), or from one of these files: a line's file gives its line and its ground (a column's layers as regions, a grid or a section as the background, a drawing as it is; a ground that changes along the line is refused: begin from its grid or section); a grid or a section gives the background, under a new line. The section spans the receivers, the shots and a tenth of the line's length past them, half the line's length deep (half again the deepest interface at least), on cells half a receiver spacing across and a quarter down; its fields change it.

### Drawing a ground

- **Regions**, listed top first: a cell takes the first region holding it, else the background. A layer holds what is above its base, a line through its points (flat past its ends); a body what is inside its outline (three points at least, or a circle, an ellipse or a rectangle by its centre and size). A region is elastic (its Vs, its Vp above Vs·√2, its density) or a soil (its type and properties, its velocities and density from sigpipe's rock physics).
- With a region selected, a click adds a point, a drag moves one and a right click removes one. The wheel zooms and a drag on the ground pans; Ctrl+Z undoes, Ctrl+Shift+Z redoes.
- **The surface** is the ground's top (none drawn, the section's top), the cells above it air. **The water table** is the soils' only (an elastic region is dry): it lies under the surface and slopes 1 in 4 at most. Each is drawn with its tool: clicks place its points, Enter ends it, Escape drops it.
- **The receivers and the shots**, placed with their tools or by their fields, stand on the surface or at their depth under it.
- **Q**, the ground's quality factor: the shear one of every layer (SPECFEM2D's standard linear solids make it at 10 Hz). Left empty, the line is elastic.
- **The source**, the line's wavelet, plotted with its band: a band, a Ricker, an Ormsby, a Klauder, a sinusoid, or a file of your own (two columns, time in s and amplitude, a sample a line, its time zero at t = 0), kept in the drawing's folder once sigpipe reads it.
- **The checks**: every cell holds a region or the background; the chosen shot's mesh, as its SPECFEM2D runs mesh it, holds 5 points per wavelength at least at the wavelet's top frequency, no folded or degenerate element and absorbing layers 4 elements thick at least, and its run's cost is said. The section draws where the chosen shot's runs are meshed: their outline, their absorbing layers and their half-space.

A refusal says why, in red. **Save** writes the drawing, its line's file and the chosen shot's mesh into its folder, and writes nothing while a cell holds no region.

### Making the line

**Make the line** saves the drawing and makes its line in a PAC job, one at a time with PAC's other jobs (queued behind the one running): its progress the SPECFEM2D runs done, stopped at will. Its records, a synthetic profile named as the drawing, are the drawing's `records/`:

- `1.mseed`, `2.mseed`, ...: a record a shot, a trace a receiver from time 0 (the ground's vertical motion, downward positive, in metres, m/s or m/s²), with `receiver_positions.yaml` and `source_positions.yaml`;
- `line.yaml` (the line's file, every key written: it makes the line again), `drawn.json` (what the line drew: each shot's record, position and time, each bad trace) and `model/` (a copy of each file `line.yaml` names): the folder moves anywhere;
- `meshes/`: each SPECFEM2D run's mesh, a picture (`.png`) and Gmsh's file (`.msh`).

A line makes the same records every time, bit for bit, on any number of cores. Made again, its new records replace those made before once they are made, its shots' waves watched going with them: a making stopped or failed leaves those as they were. Nothing is written into `data/records/`: a drawing is never begun under the name of a profile of yours, and a name a profile of yours and a drawing's records both hold is refused by the processing pages until one is renamed. Open the line on the **Active** page, as any profile.

### Visualization

The **Visualization** page shows a made line from its `records/` alone, as it was made: the drawing edited since changes nothing there until the line is made again.

- **Its model**: the drawing's regions and curves (a soil region by its soil, the water table), the Vs, Vp and density of the grid it paints, each pictured with its range, and the receivers and the shots where they stand.
- **Its meshes**: each SPECFEM2D run's, its picture and Gmsh's file (`gmsh <file>` opens it).
- **A shot's waves**: **Watch** runs the shot again in a PAC job, one at a time with PAC's other jobs and stopped at will, its SPECFEM2D run dumping 60 frames of the ground's motion (vertical and along the line, in the records' quantity) over the section. They are kept with the line, thinned to 20_000 grid points at most and scaled to their 99th percentile, written whole or not at all; a shot watched before is shown as kept, and watched again only when asked. The page plays them a frame at a time: a frame is about 0.75 MB, answered in about 6 ms (a 20_000-point view, over HTTP on the machine running PAC).

### SPECFEM2D

The backend's image holds it ([SPECFEM2D in the image](#specfem2d-in-the-image)); without Docker, sigpipe's command installs it ([For developers](#for-developers-without-docker)). A CUDA build runs only plane-strain runs with Stacey's boundaries (`absorbing_boundary: stacey`) on the GPU, the others on the CPU. `SIGPIPE_SPECFEM2D` names the folder of a build of your own (its `xmeshfem2D` and `xspecfem2D`). The runs are kept in `SIGPIPE_SPECFEM2D_CACHE` (by default `~/.cache/sigpipe/specfem2d`; in the image `/tmp/sigpipe/specfem2d`, kept for the container's life), read again rather than run. Without SPECFEM2D, the page still draws, checks and saves, and says how to install it. sigpipe's [SPECFEM2D guide](https://github.com/JoseCunhaTeixeira/sigpipe/blob/main/docs/specfem2d.md) says its two geometries and what its settings do.

### The line's file

A line's file is sigpipe's `LineDescription`: every key but `noise` and `seed` is needed. This one is a new drawing's line (`src/pac/presets/new_line.yaml`) on a column of three layers:

```yaml
ground:                       # one of five kinds, by its kind
  kind: column                # one column under every position
  column:                     # sigpipe's VelocityModel, the top layer first (the half-space's
                              # thickness is ignored), m, m/s and kg/m3
    thicknesses_m: [2.0, 3.5, 1000.0]
    shear_velocities_m_per_s: [150.0, 250.0, 450.0]
    compressional_velocities_m_per_s: [300.0, 500.0, 900.0]
    densities_kg_per_m3: [1800.0, 1900.0, 2000.0]
    position: {x_m: 0.0, y_m: 0.0, z_m: 0.0}
  # kind: changing, a ground that changes along the line: `ground`, sigpipe's LineGround (two
  #   columns, the change between them: none, varying, fault or channel, and its variation)
  # kind: grid or section, its file: path, a ground.hdf5 or sigpipe's velocity models (relative
  #   to this file)
  # kind: drawing, its file: path, a drawing.json (sigpipe's Shapes: regions, surface and water
  #   table, meshed as drawn; relative to this file)
quality_factor: 30.0          # the ground's, the shear one of every layer (SPECFEM2D's standard
                              # linear solids make it at 10 Hz); null: an elastic line
receivers:
  positions_m: null           # each receiver's x (m), increasing; null: count of them, spacing
                              # apart from x = 0
  count: 24                   # placed: theirs
  spacing_m: 2.0              # (m) placed: their gaps' median unless given (the end shots' unit)
  depths_m: null              # each receiver's depth below the surface where it stands (m); null:
                              # each on it
shots:
  every: null                 # a shot each `every` receivers inside the line too; the two end
                              # shots (1 to 10 spacings out) always
  between: false              # every shot between receivers, half-way through their gap
  positions_m: null           # or each shot's x (m), in order
  times_s: null               # each shot's time in its record (s); null: drawn (noise)
  depths_m: null              # each shot's depth below the surface where it stands (m), with
                              # positions_m (a rule's shots are drawn on it); null: each on it
record:
  duration_s: 1.5             # (s)
  sampling_frequency_hz: 1000.0 # (Hz)
  quantity: displacement      # the ground's displacement, velocity or acceleration
source:
  wavelet: {kind: band, min_frequency_hz: 4.0, max_frequency_hz: 80.0} # a blow's band (Hz), its
  # arrivals at its onset; or zero phase, its arrivals at its peak: a Ricker peaking at
  # peak_frequency_hz (Hz),
  # wavelet: {kind: ricker, peak_frequency_hz: 30.0}
  # an Ormsby, its spectrum a trapezoid (Hz), pulse_duration_s long (s),
  # wavelet: {kind: ormsby, rise_start_frequency_hz: 4.0, rise_end_frequency_hz: 8.0,
  #   fall_start_frequency_hz: 60.0, fall_end_frequency_hz: 80.0, pulse_duration_s: 0.4}
  # a Klauder, a sweep's correlation (Hz, s)
  # wavelet: {kind: klauder, start_frequency_hz: 4.0, end_frequency_hz: 80.0,
  #   sweep_duration_s: 8.0, taper_duration_s: 0.25, pulse_duration_s: 0.4}
  # a sinusoid, cycle_count periods at frequency_hz (Hz) under a Hann window, its middle its peak
  # wavelet: {kind: sinusoid, frequency_hz: 30.0, cycle_count: 3.0}
  # or one's own, a file of two columns, time (s) and amplitude, its time zero t = 0 (relative to
  # this file)
  # wavelet: {kind: file, path: wavelet.txt}
noise:
  snr_db: 20.0                # white noise this far under the waves (dB); null: none
  min_frequency_hz: null      # or within this band (Hz): both ends, or neither; a band needs snr_db
  max_frequency_hz: null
  burst_count: 0              # in each record
  spike_count: 0
  bad_traces: []              # [kind, receiver] each: ringing, reversed, clipped or dead
  min_trigger_error_s: 0.0    # the range each shot's time is drawn in (s)
  max_trigger_error_s: 0.0
  clean: false                # true: none of these (the line's clean twin)
  draw: 0                     # another number draws the noise anew, the rest as it is
specfem2d:                    # SPECFEM2D's settings (sigpipe's Specfem2D)
  geometry: plane_strain      # required: each shot's section meshed whole, a line source across
                              # it (its records a line source's); or axisymmetric (a ground the
                              # same all along, spun round the shot: a point source, exact for
                              # flat layers)
  absorbing_boundary: c-pml   # or stacey (plane strain only: the only one a GPU runs)
  bulk_quality_factor: null   # Qκ; null: the line's Q (an elastic line takes none)
  standard_linear_solid_count: 3 # the solids of the attenuation (1 to 5)
  source_type: vertical       # required: vertical, horizontal (plane strain only) or explosion
  points_per_wavelength: 5.0  # the element size: GLL points per S wavelength at the top frequency
  time_step_s: null           # (s) null: the mesh's stable one
  pml_element_count: 4        # the absorbing layers, in the coarsest elements (plain ones
                              # under Stacey)
  max_pml_stretching: 5.0     # the layers' stretch at their outer edge
  pml_damping: null           # null: vpmax/vs_min times less than SPECFEM2D's, 2 at least
  par_file_entries: []        # any other Par_file entry: [name, value] each
seed: 0                       # every random part draws from it
```

## The agent

The agent, **PACo**, answers your questions in plain words: on MASW, and on where PAC does each step. It has no tools yet: it cannot see your profiles, runs or results, and sends you to the page where you do the work. PACo's new workflow, which will process your profiles for you, comes next.

It needs a language model, which you choose in its settings (below): a provider's API (Claude, OpenAI, Gemini or Mistral, with your key), or your own server, any server speaking OpenAI's chat API (vLLM, Ollama, LM Studio, OpenRouter, a company's gateway). Running a model server is up to you: see its own documentation. Until a model is set, the rest of PAC works as usual.

### Talk to the agent

Open the **AI agent** page, type your question and press Enter, for example:
- *How do I choose the window length of an active line?*
- *Which page do I use to pick the dispersion curves?*

Under each answer, the tokens the model read and wrote for it; the list of conversations gives each one's total. The AI agent entry of the menu shows when it is answering, and when a new answer is in.

### The agent's settings

On the **AI agent** page, a click on the agent's state (its model, beside **Conversations**) opens its settings in a popup. The popup also opens by itself when PAC starts while the settings are incomplete, as when `.env` gives none. Nothing is chosen for you: the popup shows what you saved, or what `.env` sets.

The model is in one of two places: *a provider's API* (Claude, OpenAI, Gemini or Mistral: the model's name and your key), or *your server*, any server speaking OpenAI's chat API (vLLM, Ollama, LM Studio, OpenRouter, a company's gateway: its address, the model's name, its context). **Test the connection** makes one short call to the model, and counts down the minute it may take. Each time the **AI agent** page opens, PAC checks the model without calling it, at no token's cost: that your server answers, or that the provider still takes your key and knows the model's name. A key revoked since you saved it shows the agent unavailable, with the provider's reason.

The popup keeps its settings in `data/settings/assistant.env`, the API key with them, readable by you alone (never share or commit it), and applies them over `.env`'s. The settings cannot change while an answer runs: let it finish, or stop it. Saving new settings clears the conversations (their transcripts stay in `data/processing/agent_logs`), and your next message starts a new one with them. Unchanged settings cannot be saved: the button then reads *Current settings*.

### What the model's provider receives

Your messages to the agent and its answers, with PACo's instructions to the model. With a provider's API, check that this suits your data's rules. Providers charge by use: each answer shows the tokens it took.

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
uv run uvicorn pac.api.main:app --host 127.0.0.1 --port 8000
```
and the web app with `npm install && npm run dev` in `frontend/`. A clone that kept your data in `data/input` and `data/output` moves it once: [Moving to PAC's new folder names (once)](#moving-to-pacs-new-folder-names-once). On Linux, `uv sync` takes torch from PyTorch's CPU index (`[tool.uv.sources]` in `pyproject.toml`): sigpipe's Silex model runs on the CPU, and PyPI's CUDA build would add 4 GB of libraries nobody uses.

The Modeling page makes its lines with SPECFEM2D, which sigpipe's command builds, by default its tested release (v8.1.0; the command's options in sigpipe's README):
```sh
uv run python -m sigpipe.specfem2d install   # built on this system; --cuda: for NVIDIA's GPU
uv run python -m sigpipe.specfem2d check     # where it is found, its release, CPU or GPU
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
