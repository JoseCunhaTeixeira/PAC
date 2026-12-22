import { defineConfig } from "@playwright/test";

// PAC's two apps checked end to end in a headless browser: the page built and served by Vite's
// preview, on PAC's backend run from fresh folders (.e2e/data, apart from the project's own data
// and settings), SPECFEM2D found as e2e/specfem2d's stand-ins, a build of v8.1.0 for the CPU (its
// bin folder, which SIGPIPE_SPECFEM2D names, and the install command's record beside it), its
// runs stood in for as PAC's tests stand in for them (e2e/backend.py): a profile modeled and a shot's
// waves watched by PAC's jobs, into PAC's files.
const API_PORT = 8765;
const PAGE_PORT = 4173;
/** Where the tests' backend answers: a test that makes what the page then shows asks it. */
export const API_URL = `http://127.0.0.1:${API_PORT}`;
const PAGE_URL = `http://127.0.0.1:${PAGE_PORT}`;
/** PAC's folder, and the backend's data (its folders, FOLDERS): a test's helper of its own reads
 * them. */
export const PAC = new URL("..", import.meta.url).pathname;
export const DATA = new URL(".e2e/data", import.meta.url).pathname;
const FOLDERS = ["records", "modeling", "processing", "silex_models", "settings"];

export default defineConfig({
  testDir: "e2e",
  outputDir: ".e2e/results",
  // On GitHub, each failure an annotation of the run too (read without its log).
  reporter: process.env.CI ? [["github"], ["dot"]] : "list",
  timeout: 180_000,
  use: { baseURL: PAGE_URL, viewport: { width: 1_440, height: 900 } },
  // Modeling's Visualization models a profile in the backend's modeling folder, whose drawing
  // Modeling's Computing page would list and, while its profile is modeled, open: its tests run once
  // the others have.
  projects: [
    { name: "pages", testIgnore: /(modeling-visualization|assistant|touch-.*)\.spec\.ts$/ },
    { name: "modeled profiles", testMatch: /modeling-visualization\.spec\.ts$/, dependencies: ["pages"] },
    // The assistant's sessions work on the profile the pages' tests compute and pick: after them.
    { name: "assistant", testMatch: /assistant\.spec\.ts$/, dependencies: ["pages"] },
    // Phones and tablets, by touch: last, as they make runs and drawings of their own the others
    // must not see.
    { name: "touch", testMatch: /touch-.*\.spec\.ts$/, dependencies: ["modeled profiles", "assistant"] },
  ],
  webServer: [
    {
      command: [
        `rm -rf ${DATA}`,
        `mkdir -p ${FOLDERS.map((folder) => `${DATA}/${folder}`).join(" ")}`,
        `cd ${DATA}`,
        `uv run --no-sync --project ${PAC} python ${new URL("e2e/backend.py", import.meta.url).pathname} ${API_PORT}`,
      ].join(" && "),
      url: `${API_URL}/modeling/drawings`,
      env: {
        UV_NO_SYNC: "1",
        PAC_RECORDS_DIR: `${DATA}/records`,
        PAC_MODELING_DIR: `${DATA}/modeling`,
        PAC_PROCESSING_DIR: `${DATA}/processing`,
        PAC_SILEX_MODELS_DIR: `${DATA}/silex_models`,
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
