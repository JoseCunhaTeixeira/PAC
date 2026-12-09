import { defineConfig } from "@playwright/test";

// PAC's two apps checked end to end in a headless browser: the page built and served by Vite's
// preview, on PAC's backend run from fresh folders (.e2e/data, apart from the project's own data
// and settings), SPECFEM2D found as e2e/specfem2d's stand-ins, a build of v8.1.0 for the CPU (its
// bin folder, which SIGPIPE_SPECFEM2D names, and the install command's record beside it). The
// Draw page's settings are shown and no line is made: the test that looks at a made line answers
// its job's routes.
const API_PORT = 8765;
const PAGE_PORT = 4173;
const API_URL = `http://127.0.0.1:${API_PORT}`;
const PAGE_URL = `http://127.0.0.1:${PAGE_PORT}`;
const PAC = new URL("..", import.meta.url).pathname;
const DATA = new URL(".e2e/data", import.meta.url).pathname;
const FOLDERS = ["records", "modeling", "processing", "silex_models", "settings"];

export default defineConfig({
  testDir: "e2e",
  outputDir: ".e2e/results",
  timeout: 180_000,
  use: { baseURL: PAGE_URL, viewport: { width: 1_440, height: 900 } },
  webServer: [
    {
      command: [
        `rm -rf ${DATA}`,
        `mkdir -p ${FOLDERS.map((folder) => `${DATA}/${folder}`).join(" ")}`,
        `cd ${DATA}`,
        `uv run --no-sync --project ${PAC} uvicorn masw.api.main:app --host 127.0.0.1 --port ${API_PORT}`,
      ].join(" && "),
      url: `${API_URL}/modeling/drawings`,
      env: {
        UV_NO_SYNC: "1",
        MASW_RECORDS_DIR: `${DATA}/records`,
        MASW_MODELING_DIR: `${DATA}/modeling`,
        MASW_PROCESSING_DIR: `${DATA}/processing`,
        MASW_SILEX_MODELS_DIR: `${DATA}/silex_models`,
        PAC_SETTINGS_DIR: `${DATA}/settings`,
        SIGPIPE_SPECFEM2D: new URL("e2e/specfem2d/bin", import.meta.url).pathname,
        CORS_ORIGINS: PAGE_URL,
      },
      timeout: 120_000,
    },
    {
      command: `npx vite build --outDir .e2e/dist --emptyOutDir && npx vite preview --outDir .e2e/dist --host 127.0.0.1 --port ${PAGE_PORT} --strictPort`,
      url: PAGE_URL,
      env: { VITE_API_URL: API_URL },
      timeout: 120_000,
    },
  ],
});
