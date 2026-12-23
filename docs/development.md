# PAC for developers

This page is for people who run PAC without Docker, work on its code, or look after its images. To use PAC, read the [README](../README.md).

## Run PAC without Docker
You need [Git](https://git-scm.com/downloads), Python 3.14, [uv](https://docs.astral.sh/uv/) and, for the web app, [Node.js](https://nodejs.org/) 22:
```sh
git clone https://github.com/JoseCunhaTeixeira/PAC.git
cd PAC
uv sync                                              # PAC, its dev tools, its agent (PACo) and sigpipe, both from GitHub
uv run python -m sigpipe.silex bundle /path/to/your/silex   # the Silex model sigpipe bundles, from a silex checkout, once on this machine
uv run uvicorn pac.api.main:app --host 127.0.0.1 --port 8000
```
Then run the web app with `npm install && npm run dev` in `frontend/`.

On Linux, `uv sync` takes torch from PyTorch's CPU index (`[tool.uv.sources]` in `pyproject.toml`). PAC runs sigpipe's Silex model on the CPU (it sets `KERAS_TORCH_DEVICE=cpu` where it is not set). PyPI's CUDA build would add 4 GB of libraries nobody uses.

A clone that kept your data in `data/input` and `data/output` moves it once. Follow [Moving to PAC's new folder names (once)](../README.md#moving-to-pacs-new-folder-names-once), with these differences. In step 1, stop the backend you started. In step 2, run `git pull`. In step 4, run `uv sync`, then start the backend as before.

## The Silex model
sigpipe's git holds no copy of the Silex model it bundles. Its command, above, copies the model from a silex checkout (`git clone https://github.com/JoseCunhaTeixeira/silex.git`) into `~/.local/share/sigpipe/silex`. Do this once on a machine. sigpipe finds the model there whatever `uv sync` reinstalls. Without it, the Petrophysical inversion page lists only the models you import, and the tests stop at once, saying how to get it.

## SPECFEM2D
The Modeling app models its profiles with SPECFEM2D. sigpipe's command builds it. By default it builds the tested release (v8.1.0). The command's options are in sigpipe's README.
```sh
uv run python -m sigpipe.specfem2d install   # built on this system (with Open MPI where installed); --cuda: for NVIDIA's GPU
uv run python -m sigpipe.specfem2d check     # where it is found, its release, CPU or GPU, with MPI or not
```
- Each shot is run as a section (plane strain), the one geometry PAC runs. sigpipe's [SPECFEM2D guide](https://github.com/JoseCunhaTeixeira/sigpipe/blob/main/docs/specfem2d.md) describes its two geometries (the other, a run spun about its shot, is by code alone) and what its settings do.
- A CUDA build runs on the GPU only the runs without C-PML (`absorbing_boundary: stacey`, Stacey's boundaries, or `none`, free edges). The runs with C-PML stay on the CPU.
- `SIGPIPE_SPECFEM2D` names the folder of a build of your own. It holds `xmeshfem2D` and `xspecfem2D`.
- `SIGPIPE_SPECFEM2D_CACHE` names the folder where the runs are kept. By default it is `~/.cache/sigpipe/specfem2d`. In the Docker image it is `/tmp/sigpipe/specfem2d`, kept for the container's life. A run in the cache is read again instead of being run again. The cache also holds the frames SPECFEM2D wrote of the run's waves. It keeps 2 GiB of them at most, and drops the runs least recently read first.
- Without SPECFEM2D, the Drawing page still draws, checks and saves. It says how to install SPECFEM2D.
- In the Docker image, SPECFEM2D is built with Open MPI. A run shares the cores it is given. The backend's `shm_size` gives its processes the memory they share.

## The agent's model in `.env`
Set the agent's model in its settings popup, or in a `.env` file in the `PAC` folder, which the backend reads when started from there (`PACO_LLM_PROVIDER`, `PACO_LLM_MODEL`, `PACO_LLM_API_KEY` or `PACO_LLM_BASE_URL`, `PACO_LLM_CONTEXT`). The popup's settings win. The Compose file passes the same variables from `.env` to the backend.

## Checks and tests
`uv run pre-commit install` makes each commit run ruff, pyright and the web app's checks. CI runs them too, with the tests: `uv run pytest`, and `npm test` in `frontend/`.

## A drawing's files
The Modeling app keeps each drawing in a folder of `data/modeling/`:

- `data/modeling/`
    - `my_drawing/`: a drawing
        - `drawing.json`: the drawing. It holds its model (its span, depth and cells), its interfaces and layers or its background, its shapes, its surface and its water table.
        - `profile.yaml`: its profile's file (see below). The drawing is its ground.
        - `wavelet.txt`: the source's wavelet, where it is a file of your own (its suffix is yours).
        - `section.hdf5`: its background, where the drawing began over a run's inverted section. It holds the section's Vs and Vp, and the one density given.
        - `shot_mesh/shot<n>/`: the chosen shot's mesh and model files, as SPECFEM2D reads them. **Save** writes them to check the shot before the profile is modeled. There are none until the profile places its receivers and a shot.
        - `records/`: the records modeled for its profile (see below), a synthetic profile named as the drawing.
        - `wavefields/`: the waves of its profile's SPECFEM2D runs, kept when the profile is modeled. `<run>.hdf5` holds a run's waves, named as its mesh. `shots.json` says which run's waves each shot has.
    - `my_profile.yaml`: a profile's file a drawing can begin from. A grid (`.hdf5`) or a section of columns (`.json`) can be there too.

A drawing names files of `data/modeling/` alone (what it begins from, its background, its wavelet's file), as the page may reach PAC over the network. A file elsewhere, by its path or up out of the folder, is refused. Move it into the folder.

## A modeled profile's `records/` folder
The profile's records are a synthetic profile, named as the drawing:

- `1.mseed`, `2.mseed`, ...: one record per shot, with one trace per receiver from time 0. A trace is the ground's vertical motion, downward positive, in metres, m/s or m/s². `receiver_positions.yaml` and `source_positions.yaml` come with them.
- `profile.yaml` (the profile's file, every key written, so it models the profile again), `drawn.json` (what the profile drew: each shot's record, position and time, each bad trace) and `model/` (a copy of each file `profile.yaml` names). The folder can move anywhere.
- `meshes/`: each SPECFEM2D run's mesh itself (`.hdf5`, sigpipe's `MeshedRun`, which the Visualization page draws), a picture of it (`.png`) and Gmsh's file (`.msh`). Gmsh's file opens with `gmsh <file>`.

A profile is modeled into the same records every time, bit for bit, on any number of cores. Each SPECFEM2D run also keeps its waves, 60 frames of the ground's motion over the section, for the Visualization page (`wavefields/`, above). A profile modeled again replaces its records and waves once the new ones are done. A modeling stopped or failed leaves the old ones as they were. Nothing is written into `data/records/`. A drawing is never begun under the name of a profile of yours. A name that a profile of yours and a drawing's records both hold is refused by the processing pages until one is renamed.

## The profile's file
A profile's file is sigpipe's `ProfileDescription`. Each key and what it does is said in sigpipe's [SPECFEM2D guide](https://github.com/JoseCunhaTeixeira/sigpipe/blob/main/docs/specfem2d.md#a-profile-from-its-file), which a test holds to the code. A new drawing's profile is `src/pac/presets/new_profile.yaml`. Its ground is the drawing (`drawing.json` beside it). It has Q 30, no receiver nor shot placed yet, 1.5 s at 1 kHz, a blow's band from 4 to 80 Hz, white noise 20 dB under the waves, and plane strain with C-PML edges. The Drawing page takes a profile in plane strain alone. A profile's file spun about its shots (`geometry: axisymmetric`) is refused, with the reason.

## How the images are published
A backend image and a frontend image are built and published to GitHub Container Registry: [`ghcr.io/josecunhateixeira/pac-backend`](https://github.com/JoseCunhaTeixeira/PAC/pkgs/container/pac-backend) and [`ghcr.io/josecunhateixeira/pac-frontend`](https://github.com/JoseCunhaTeixeira/PAC/pkgs/container/pac-frontend). This happens on every push to `main`, once its tests pass. The two images are published together, once each starts (the backend listing its Silex model). They are never published over a newer commit's images. Only the newest of each is kept, tagged `latest` and `sha-<short-sha>` by its commit.
