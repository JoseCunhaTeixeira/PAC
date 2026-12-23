# PAC — Passive and Active Computation of MASW

[![License: AGPL v3](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14808813.svg)](https://doi.org/10.5281/zenodo.14808813)

PAC is an app to process **Multichannel Analysis of Surface Waves (MASW)** data recorded on linear arrays. It works with **active** and **passive** seismic data. It extracts dispersion images, lets you pick the dispersion curves, and inverts them into shear-wave velocity (Vs) profiles.

PAC runs on your own computer. You start it once, then use it in your web browser at `http://localhost:5173`. Your data stays on your computer, unless you use the AI agent with an online model provider. [What the provider receives](#what-the-provider-receives) says what the provider gets.

## Features
- **Active, passive and passive-active processing.** Passive processing needs no source positions. It uses automatic source detection and seismic interferometry. Passive-active processing applies cross-correlation to active data, which can give better dispersion images.
- **Dispersion picking** with a lasso or with Auto-pick.
- **Seismic inversion.** Bayesian inversion of the picked curves into Vs profiles. The data choose the number of layers, or you set it.
- **Petrophysical inversion** into soil profiles, with an AI model from [silex](https://github.com/JoseCunhaTeixeira/silex). Use PAC's model or import your site's own.
- **Modeling.** Draw a ground, place receivers and shots, and model the records with SPECFEM2D.
- **AI agent.** PACo processes a profile with you and answers your questions. It uses a provider's API (Claude, OpenAI, Gemini or Mistral) or your own server. See [The agent](#the-agent).

PAC's computing is done by [sigpipe](https://github.com/JoseCunhaTeixeira/sigpipe), a signal processing Python pipeline.

## Screenshots
<img alt="Active computing: a profile's shots, receivers and MASW windows" src="docs/readme/active.png" />
<img alt="Dispersion picking: a window's dispersion image and its picked curve" src="docs/readme/picking.png" />
<img alt="Visualization: the profile's Vs, uncertainty and interface sections" src="docs/readme/inversion.png" />
<img alt="AI agent: PACo answering a question about the profile's inversion" src="docs/readme/agent.png" />
<img alt="Drawing: a ground drawn with its receivers and shots, ready to model" src="docs/readme/drawing.png" />
<img alt="Modeling's Visualization: a modeled shot's waves through the ground and its record" src="docs/readme/waves.png" />

## Install and run
**Option 1** (recommended) runs ready-made images. **Option 2** builds PAC from the source code. Choose it to change the code, to use NVIDIA GPUs, or to run PAC on a server.

### What you need
- **Docker**, a free tool that runs PAC in ready-made "containers", so you install no Python, Node or scientific library. Get it from [docs.docker.com/get-docker](https://docs.docker.com/get-docker/). Install **Docker Desktop** on Windows or macOS, or **Docker Engine** on Linux. A recent install has the `docker compose` command PAC needs. Write it with a space, not as the older `docker-compose`.
- **A terminal** to type a few commands. Use *Terminal* on macOS or Linux, or *PowerShell* on Windows (press the Start key and type "PowerShell").

To check that Docker is ready, run this:
```sh
docker compose version
```
If it prints a version number, you are ready. On Windows and macOS, keep Docker Desktop running whenever you use PAC.

### Option 1: Run the published images (recommended)
**Step 1. Create a folder for PAC.** Choose any place, such as your home folder. PAC needs five data folders inside it. They are `data/records` (your records), `data/processing` (its results), `data/modeling` (the Modeling app's files), `data/settings` (the agent's settings) and `data/silex_models` (the Silex models you import).

On macOS or Linux:
```sh
# Creates the folders, then enters the "pac" folder.
mkdir -p pac/data/records pac/data/processing pac/data/modeling pac/data/settings pac/data/silex_models
cd pac
```
On Windows (PowerShell):
```powershell
mkdir pac\data\records, pac\data\processing, pac\data\modeling, pac\data\settings, pac\data\silex_models
cd pac
```
You can also create the folders with Finder or File Explorer. Run the next commands from inside the `pac` folder.

**Step 2. Download the Compose file.** `docker-compose.prod.yml` is the file that tells Docker what to run. Save it in your `pac` folder.

On macOS or Linux:
```sh
curl -O https://raw.githubusercontent.com/JoseCunhaTeixeira/PAC/main/docker-compose.prod.yml
```
On Windows (PowerShell):
```powershell
curl.exe -O https://raw.githubusercontent.com/JoseCunhaTeixeira/PAC/main/docker-compose.prod.yml
```
Or right-click [this link](https://raw.githubusercontent.com/JoseCunhaTeixeira/PAC/main/docker-compose.prod.yml), choose "Save link as…", and save the file in your `pac` folder.

**Step 3. Start PAC.** The command is the same on every system:
```sh
docker compose -f docker-compose.prod.yml up -d
```
`-f` names the file you downloaded. `-d` runs PAC in the background. The first start downloads the two PAC images and can take a few minutes. PAC keeps running, even after a reboot, until you stop it.

**Step 4. Open the app.** Go to http://localhost:5173 in your browser. Two test profiles are there to try. To add your own data, see [Your data](#your-data). If the page does not load, wait a minute and refresh it, or see [Troubleshooting](#troubleshooting).

The published backend image holds SPECFEM2D, built for the CPU. For NVIDIA GPUs, build from the source code. See [SPECFEM2D in the image](#specfem2d-in-the-image).

#### Everyday commands
Run these from inside your `pac` folder.

**Watch the logs.** Ctrl-C stops watching, not PAC.
```sh
docker compose -f docker-compose.prod.yml logs -f
```
**Update PAC.** Run both commands, in this order:
```sh
# 1. Downloads the newest images.
docker compose -f docker-compose.prod.yml pull

# 2. Restarts PAC with them.
docker compose -f docker-compose.prod.yml up -d
```
Is your data still in `data/input` and `data/output`? Follow [Moving to PAC's new folder names (once)](#moving-to-pacs-new-folder-names-once) first.

**Stop PAC.** Your data is not touched. Start PAC again with the Step 3 command.
```sh
docker compose -f docker-compose.prod.yml down
```

> **Note:** The published images expect the backend at `http://localhost:8000`, so your browser and Docker must run on the same computer. To open PAC from another computer, use Option 2. See [PAC on a server](#pac-on-a-server).

### Option 2: Build from the source code
You need [Git](https://git-scm.com/downloads) to download the source code. No Git? On the [repository page](https://github.com/JoseCunhaTeixeira/PAC), click **Code → Download ZIP**, unzip it, and skip the `git clone` line. To update, download the ZIP again in place of `git pull`.

**Step 1. Get the source code.**
```sh
git clone https://github.com/JoseCunhaTeixeira/PAC.git
cd PAC/
```
**Step 2. Build and start PAC.**
```sh
# The first build takes several minutes. Later builds reuse Docker's cache and are much faster.
docker compose up --build -d
```
Then open http://localhost:5173 in your browser. Your data stays in the `data/` folder of `PAC` when the containers restart.

#### Everyday commands
Run these from inside the `PAC` folder. You do not need the `-f` flag here.

**Watch the logs.** Ctrl-C stops watching, not PAC.
```sh
docker compose logs -f
```
**Update PAC.** Run both commands, in this order:
```sh
# 1. Downloads the latest source code.
git pull

# 2. Rebuilds the images and restarts what changed.
docker compose up --build -d
```
Is your data still in `data/input` and `data/output`? Follow [Moving to PAC's new folder names (once)](#moving-to-pacs-new-folder-names-once) first.

**Stop PAC.** Your data is not touched. Start PAC again with the Step 2 command.
```sh
docker compose down
```

### Advanced build options (Option 2)
You do not need these to use PAC. Set them before you run `docker compose up --build -d`. Some go in a file named `.env` in the `PAC` folder. Create it if it is not there.

#### SPECFEM2D in the image
The backend image builds SPECFEM2D, which the Modeling app uses to model records. By default, like the published image, it builds the release sigpipe is tested on (v8.1.0) for the CPU, with Open MPI.

**Another release.** In `.env`, set `SPECFEM2D_VERSION` to a tag or a branch of SPECFEM2D's repository, and `SPECFEM2D_COMMIT` to the commit it is at. The build checks the commit. sigpipe warns that such a release is untested.

**NVIDIA GPUs.** Install [NVIDIA's Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Then print your GPU's compute capability:
```sh
nvidia-smi --query-gpu=compute_cap --format=csv,noheader
```
In `.env`, set `SPECFEM2D_CUDA` to the first line of this list that fits it:
- 9.0 or higher: `cuda12`
- 8.0 or higher: `cuda11`
- 7.5 or higher: `cuda10`
- 7.0 or higher: `cuda9`
- 6.0 or higher: `cuda8`
- 5.2 or higher: `cuda7`

Then use this command each time, in place of `docker compose up --build -d`:
```sh
docker compose -f docker-compose.yml -f docker-compose.cuda.yml up --build -d
```
A CUDA build runs on the GPU only the runs whose domain edges are **Stacey** or **Free**. Runs with **C-PML** edges run on the CPU.

**A build of your own.** You can give PAC your own build of SPECFEM2D, so nothing is compiled. Its folder must hold `bin/xmeshfem2D` and `bin/xspecfem2D`. It must run on the image's system, which is Debian stable, or Ubuntu 24.04 with the CUDA file. Create a file named `docker-compose.specfem2d.yml`:
```yaml
services:
  backend:
    build:
      additional_contexts:
        specfem2d: /path/to/your/specfem2d
```
Then start PAC with this command:
```sh
docker compose -f docker-compose.yml -f docker-compose.specfem2d.yml up --build -d
```
With Docker alone, use `docker build --build-context specfem2d=/path/to/your/specfem2d .` instead.

#### The Silex model in the image
The published image holds the Silex model that the Petrophysical inversion page uses. An image you build holds it only if you give the build a copy of the [silex](https://github.com/JoseCunhaTeixeira/silex) repository:
```sh
git clone https://github.com/JoseCunhaTeixeira/silex.git
```
Then create a file named `docker-compose.silex.yml`:
```yaml
services:
  backend:
    build:
      additional_contexts:
        silex: /path/to/your/silex
```
Start PAC with this command:
```sh
docker compose -f docker-compose.yml -f docker-compose.silex.yml up --build -d
```
If you also use the CUDA file, add one more `-f` for it. With Docker alone, use `docker build --build-context silex=/path/to/your/silex .` instead. Without the silex copy, the image has no bundled model, and the page lists only the models you import.

### PAC on a server
PAC can run on a server and be opened from other computers' browsers. Use Option 2. Before you start PAC, add the server's address to `.env` in the `PAC` folder. Replace `server` with the name or IP address the other computers use:
```sh
echo "PAC_API_URL=http://server:8000" >> .env
echo "PAC_WEB_URL=http://server:5173" >> .env
```
Then start PAC with `docker compose up -d --build`. Open http://server:5173 from any computer of your network.

**Caution:** anyone who reaches the server's ports 5173 and 8000 can use PAC and its agent. Keep the server on a private network (or behind a VPN), and never open these ports to the internet.

### Troubleshooting
- **`'docker' is not recognized` or `docker: command not found`.** Docker is not installed, or you opened the terminal before installing it. Install [Docker](https://docs.docker.com/get-docker/), then open a **new** terminal.
- **`Cannot connect to the Docker daemon` or `error during connect`.** Docker is not running. Start Docker Desktop and wait until it has loaded.
- **`permission denied ... docker.sock` (Linux).** Put `sudo` before the command. Or, better, [add your user to the `docker` group](https://docs.docker.com/engine/install/linux-postinstall/), then log out and in once.
- **`port is already allocated` or `address already in use`.** Another program uses port 5173 or 8000. Close it. Or change the number on the **left** of the colon under `ports:` in the Compose file (for example `5174:...`), and open that port instead.

## Your data
PAC reads your records from `data/records/` and writes its results to `data/processing/`.

```
data/
  records/                       your seismic records, one folder per profile
    active_profile_1/            an active profile, one shot per file
      file1.dat
      file2.dat
      receiver_positions.yaml
      source_positions.yaml
    passive_profile_2/           a passive profile
      file1.dat
      file2.dat
      receiver_positions.yaml
  processing/                    PAC's results, one folder per profile
    active_profile_1/
      20260926-101557-75d0/      one run
    passive_profile_2/
  modeling/                      the Modeling app's drawings and records
```

- Records can be in any format ObsPy can read, such as SEG-2 `.dat` files. Every file that is not `.yaml` or `.json` is read as a record.
- An **active** profile needs receiver positions **and** source positions. A **passive** profile needs receiver positions only. A profile without `source_positions.yaml` is passive.
- `receiver_positions.yaml` and `source_positions.yaml` give positions as `x_m` and `z_m`, in metres. The receivers follow the order of the traces. The source file lists every record and nothing else. The two test profiles show the format.

To process your own data, drop its profile folder into `data/records/`. You do not need to restart PAC.

Each time you compute a profile, PAC writes a new **run** in `data/processing/<profile>/`. Its folder is named by its UTC date and time, such as `20260926-101557-75d0`. The pages show your local time. A run holds one `xmid_<position>` folder per window, named by the window's middle in metres.

The first time PAC starts with an empty `data/records`, it adds two test profiles to try. They are `test_active_profile` (25 shots on 96 receivers) and `test_passive_profile` (10 records of ambient noise). A `data/records` that already holds something is left as it is. Your results stay in `data/processing` when the containers stop.

### Moving to PAC's new folder names (once)
Older versions of PAC kept your records in `data/input` and your results in `data/output`. PAC now reads only `data/records`, `data/processing` and `data/modeling`. Move your data once, from inside your PAC folder (`pac` with Option 1, `PAC` with Option 2). Until you do, PAC does not start if an older Compose file still mounts the old folders.

1. **Stop PAC.** Run `docker compose -f docker-compose.prod.yml down` (Option 1) or `docker compose down` (Option 2).
2. **Get the new PAC.** For Option 1, download `docker-compose.prod.yml` again (Option 1, Step 2). For Option 2, run `git pull`. Do this before the move, because git moves the test profiles into `data/records` itself.
3. **Move your data.** Move what `data/input` and `data/output` hold into `data/records` and `data/processing`. Make `data/modeling`, and remove the emptied old folders. On macOS or Linux:
   ```sh
   mkdir -p data/records data/processing data/modeling
   find data/input -mindepth 1 -maxdepth 1 -exec mv -n {} data/records/ \;
   find data/output -mindepth 1 -maxdepth 1 -exec mv -n {} data/processing/ \;
   rmdir data/input data/output   # refused if an entry stayed, because one of that name was already there
   ```
   On Windows (PowerShell):
   ```powershell
   mkdir -Force data\records, data\processing, data\modeling
   Get-ChildItem -Force data\input | Move-Item -Destination data\records
   Get-ChildItem -Force data\output | Move-Item -Destination data\processing
   (Get-Item data\input).Delete(); (Get-Item data\output).Delete()   # refused if an entry stayed, because one of that name was already there
   ```
4. **Start PAC.** For Option 1, run `docker compose -f docker-compose.prod.yml pull`, then `docker compose -f docker-compose.prod.yml up -d`. For Option 2, run `docker compose up --build -d`.

## Using PAC
PAC has two apps, **Processing** and **Modeling**. [PAC's guide](src/pac/guide.md) describes every page step by step.

### Processing
**Active**, **Passive** and **Passive-active** compute a dispersion image for each MASW window along a profile. Use **Active** for shots, **Passive** for ambient noise, and **Passive-active** to treat the shots of an active profile as noise. Choose the profile, set the window **Length** and **Step** (in receivers), and click **Compute**.

**Dispersion picking** is where you pick the curve of each window. Choose a **Profile**, a **Run** and a window. To pick by hand, draw a loop with the lasso around one mode, type its mode number (0 is rayleigh_0, the fundamental mode), and click **Pick**.

Or click **Auto-pick rayleigh_0**.
- It picks the selected window's mode 0 as the agent (PACo) does. Each frequency is picked at the brightest peak along the ridge, as a lasso picks.
- The field beside the button limits the longest wavelength kept, in window lengths. It takes 1 or more. Empty means no limit.
- It replaces the window's rayleigh_0 and keeps your other curves. If it finds none, use the lasso.

Nothing a new pick replaces is deleted. It goes to the window's `replaced/` folder. **Picked curves** lists each curve as **Automatic** or **By hand**.

On a dispersion image, two dashed lines mark the shortest wavelength the window resolves (2 receiver spacings) and the longest it reaches (3 window lengths). They are for information only. Hover over a line to see its name.

**Seismic inversion** inverts the picked curves into Vs profiles, window by window. Choose a **Profile**, a **Run**, the modes and the windows. In **Layers**, choose **By the data** (the inversion finds the layers) or **Fixed** (you give them). Click **Invert**.

**Petrophysical inversion** inverts the fundamental mode of each window into a soil column. Choose a **Profile**, a **Run**, the windows and a **Silex model**. Each model is trained for one site. To use your site's own model, click **Import a model** and choose a zip of its folder (`network.keras`, `card.json` and `vocabulary.json`). Click **Invert**.

**Visualization** reviews a run. Its **History** says when, where and by whom each step was done (**PACo** or **User**). Each window is coloured by its checks. Green is within limits, orange is beyond a limit, and red is refused or failed. Select a window to see its image, picks, Vs model and soils. **Model this section** begins a Modeling drawing from the inverted ground. The bin beside the run erases it for good, after you confirm.

### Modeling
**Drawing** is where you draw a ground, place receivers and shots on its surface, and model the records with SPECFEM2D. SPECFEM2D models each shot as a 2D section (plane strain). The result is a synthetic profile, kept with its drawing. The processing pages list it with your profiles, so use a name none of your profiles has. **Save** keeps the drawing in `data/modeling`. The bin beside it erases the drawing for good, after you confirm. sigpipe's [SPECFEM2D guide](https://github.com/JoseCunhaTeixeira/sigpipe/blob/main/docs/specfem2d.md) says what the settings do.
1. Choose **New drawing…** or one of your drawings. For a new one, set **Begin from** to **A blank ground**, a file in `data/modeling`, or **A run's inverted section**. Click **Begin the drawing**.
2. In the **Ground** tab, draw the layers and shapes. Each is **Elastic** or a **Soil**. Soils go on top and need a **Water table**.
3. In the **Profile** tab, place the receivers and the shots on the surface. Set the records, the source and the noise.
4. In the **SPECFEM2D** tab, set the mesh and the domain's edges (**C-PML**, **Stacey** or **Free**).
5. In the **Checks** tab, click **Check** to mesh and check every shot's run and to estimate the modeling time. A check is never required.
6. Set the **cores**, then click **Model**. It saves the drawing and models the records. **Stop** keeps the previous profile. Afterwards, click **Open in Visualization** or **Open on the Active page**.

**Visualization** shows a modeled profile. Click a shot's star to pick the shot. The tabs show:
- **Model**: the ground as modeled.
- **Meshes**: the mesh of the run that modeled the shot.
- **Shots**: the shot's record and its spectrum.
- **Waves**: the shot's wave field, frame by frame, beside its record.

## The agent
The agent, **PACo**, processes a profile with you. It also answers questions about MASW and about using PAC.

Ask it to process a profile, and it goes step by step. At each step, it shows dispersion images, one row per choice (the window length, the shots used, the mute, the stacking...). You keep the clearest row for the whole profile. A step with one choice, or one you set in your request, is kept without asking. PACo then computes and picks the profile. You can leave windows out or pick them by hand. It inverts the profile on its own, checks every curve and model, and gives its reasons. On request, it also inverts the curves into soils.

### Choose its model
PACo needs a language model. Until you set one, the rest of PAC works as usual. Use a **provider's API** (Claude, OpenAI, Gemini or Mistral, with your key), or **your own server**. Your server can be any server that speaks OpenAI's chat API, such as vLLM, Ollama, LM Studio, OpenRouter or a company gateway.

To set the model, click the agent's state on the **AI agent** page, beside **Conversations**. The settings popup opens.
1. Choose **A provider's API** or **Your server**.
2. Give the model's name and your API key. For your server, give its address too. There, the API key and the context size are optional.
3. Click **Test the connection**. It makes one short call to the model. Then click **Save**.

PAC keeps your settings, with your API key, in `data/settings/assistant.env`. Never share this file or commit it. Whoever runs PAC can read it. If you hand PAC to others, let each person use their own key, or a key with a spending limit.

Saving another model clears the conversations. Their transcripts stay in `data/settings/conversations`. **Advanced settings**, in the same popup, change the **workers** (the windows PACo computes at once), what each step's set tries, and the frequencies and velocities of the images. **Defaults** restores PACo's values. PAC saves what the sets try and the images' ranges in `data/settings/assistant_choices.yaml`.

### Talk to the agent
Open the **AI agent** page, type your request and press Enter. For example:
- *Process active_profile_1 in active mode*
- *How do I choose the window length of an active profile?*
- *How do I pick a dispersion curve by hand?*

When PACo asks about a step, click the button under its answer (**Choose** or **Check the picks**). Click the clearest row, then **Send** (**Compute** on the step that computes the profile). On the picks page, click the windows to leave out, then **Invert**. To ask for something else, type it in **Remark** and click **Send**. PACo's runs appear on **Visualization** like any other run.

### What the provider receives
With a provider's API, PAC sends the provider your messages and the agent's answers. It also sends PACo's instructions to the model, and what PACo's tools give it: your profiles' and runs' names, settings and summaries, and the pages of PAC's guide that PACo reads. It never sends images. Your own server receives the same. Check that this suits the rules for your data. Providers charge by use. Each answer shows the tokens it took.

### If something goes wrong
| What you see | What to do |
|---|---|
| *The agent is not available: ...* | The message says what is wrong, such as a key the provider refuses, a model name it does not know, or a server that does not answer. Click the agent's state, beside **Conversations**, fix it, and click **Test the connection**. |
| The settings popup opens at every start | The settings are incomplete. Choose a model, and save. |

## For developers
To run PAC without Docker, work on its code, or see how its images are published, read [docs/development.md](docs/development.md).

## License
Copyright (c) 2026 J. Cunha Teixeira. This project is under the GNU Affero General Public License v3.0 or later (see `LICENSE`).

### Third-party software
The backend image, published or built, includes [SPECFEM2D](https://github.com/SPECFEM/specfem2d), free software under the GNU General Public License, version 3 or later. The image builds it from SPECFEM2D's source with one small fix, which corrects its C-PML boundaries under attenuation. The fix is the patch in sigpipe's [`build.sh`](https://github.com/JoseCunhaTeixeira/sigpipe/blob/main/src/sigpipe/algorithms/forward/waveform/fullwave/build.sh), applied to the source before the build.

To print the commit of SPECFEM2D the image uses, run this command:
```sh
docker run --rm --entrypoint cat ghcr.io/josecunhateixeira/pac-backend /opt/specfem2d/sigpipe-specfem2d.json
```
The file also says `"cpml_attenuation_fix": true` when the fix was applied. The image's labels `specfem2d.license`, `specfem2d.source` and `specfem2d.modified` give its license, its repository and its change.

## Citation
Please cite as:
> Cunha Teixeira, J. (2025). PAC - Passive and Active Computation of MASW. Zenodo. doi:[10.5281/zenodo.14808813](https://doi.org/10.5281/zenodo.14808813)


## Acknowledgments
This work was developed with contributions from the geophysics research community. Special thanks to open-source developers for their invaluable tools.
The algorithms are based on the PhD thesis of José Cunha Teixeira, funded by a cooperation between Sorbonne University, Mines Paris - PSL, SNCF Réseau, and the European Union's Horizon Europe research and innovation program under Grant Agreement No 101101966.
Please refer to:
> Cunha Teixeira, J., Bodet, L., Dangeard, M., Gesret, A., Hallier, A., Rivière, A., Burzawa, A., Cárdenas Chapellín, J. J., Fonda, M., Sanchez Gonzalez, R., Dhemaied, A., & Boisson Gaboriau, J. (2025). Nondestructive testing of railway embankments by measuring multi-modal dispersion of surface waves induced by high-speed trains with linear geophone arrays. *Seismica*, *4*(1). doi:[10.26443/seismica.v4i1.1150](https://doi.org/10.26443/seismica.v4i1.1150)

> Cunha Teixeira, J., Bodet, L., Rivière, A., Solazzi, S. G., Hallier, A., Gesret, A., El Janyani, S., Dangeard, M., Dhemaied, A., & Boisson Gaboriau, J. (2025). Neural Machine Translation of Seismic Ambient Noise for Soil Nature and Water Saturation Characterization. *Geophysical Research Letters*, *52*(13), e2025GL114852. doi:[10.1029/2025GL114852](https://doi.org/10.1029/2025GL114852)
