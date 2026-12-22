import { type APIRequestContext, expect } from "@playwright/test";
import { API_URL } from "../playwright.config";

// What the end-to-end tests make through the backend before they look at it: a run of the stored
// profile computed, its windows picked and inverted; a drawing seeded; a profile modeled.

/** The backend's stored active profile (e2e/backend.py: 12 receivers, a shot at each end). */
export const PROFILE = "shots";

/** A run of the stored profile computed through the backend, as the Active page posts it: the
 * preset's processing, 6 receivers a window, every 3 (windows at 2.5, 5.5 and 8.5 m). */
export async function computed(request: APIRequestContext): Promise<string> {
  const { processing } = await (await request.get(`${API_URL}/presets/active`)).json();
  const windowing = { ...processing.windowing, receiver_count: 6, receiver_step: 3 };
  const posted = await request.post(`${API_URL}/jobs/processing`, {
    data: { profile: PROFILE, processing: { ...processing, windowing }, workers: 1 },
  });
  let job = await posted.json();
  // Queued behind the job that runs (PAC runs one at a time), then running.
  await expect
    .poll(async () => (job = await (await request.get(`${API_URL}/jobs/${job.id}`)).json()).state, { timeout: 60_000 })
    .not.toMatch(/^(queued|running)$/);
  expect(job.state).toBe("succeeded");
  return job.run;
}

/** Mode 0 picked on the window at `xmidM` of run `run`, by a box around its ridge, as PAC's tests
 * pick it (tests/test_quality.py's BOX). */
export async function boxed(request: APIRequestContext, run: string, xmidM: number) {
  const box = { min_frequency_hz: 10, max_frequency_hz: 60, min_velocity_m_per_s: 100, max_velocity_m_per_s: 400, mode: 0 };
  const picked = await request.post(`${API_URL}/dispersion/${encodeURIComponent(run)}/windows/${xmidM}/picks/box`, { data: box });
  expect(picked.ok()).toBe(true);
}

/** The picked windows at `positionsM` of run `run` inverted through the backend: one layer over a
 * half-space, a short sampling. */
export async function inverted(request: APIRequestContext, run: string, positionsM: number[]) {
  const prior = {
    kind: "fixed",
    layers: [
      { max_shear_velocity_m_per_s: 400, max_thickness_m: 5 },
      { max_shear_velocity_m_per_s: 400, min_thickness_m: null, max_thickness_m: null },
    ],
  };
  const sampling = { iteration_count: 1_000, burn_in_count: 100, chain_count: 2 };
  const posted = await request.post(`${API_URL}/jobs/inversion`, {
    data: { folder: run, positions_m: positionsM, workers: 1, modes: [0], prior, sampling },
  });
  let job = await posted.json();
  await expect
    .poll(async () => (job = await (await request.get(`${API_URL}/jobs/${job.id}`)).json()).state, { timeout: 120_000 })
    .not.toMatch(/^(queued|running)$/);
  expect(job.state).toBe("succeeded");
}

/** A drawing `name` begun, `drawn` into where given, and saved with its profile through the API: four
 * receivers, a shot a spacing past each end (two runs). */
export async function seeded(request: APIRequestContext, name: string, drawn: (drawing: Drawing) => void = () => {}) {
  const begun = await request.post(`${API_URL}/modeling/drawings`, { data: { name, start: null } });
  expect(begun.status(), await begun.text()).toBe(201);
  const { drawing, profile } = await begun.json();
  drawn(drawing);
  profile.receivers = { positions_m: [40, 42, 44, 46], spacing_m: 2 };
  profile.shots = { ...profile.shots, positions_m: null, end_spacing_count: 1 };
  const saved = await request.post(`${API_URL}/modeling/drawings/${name}/save`, { data: { drawing, profile, shot: 0 } });
  expect(saved.status(), await saved.text()).toBe(204);
}

// A drawing as PAC's routes give it: its interfaces, its layers (the half-space last) and the
// shapes over them, the top one first.
export type Drawing = { span_m: [number, number]; interfaces: object[]; layers: object[]; shapes: object[]; [part: string]: unknown };

/** The drawing begun blank (one layer, the half-space, over 0 to 100 m and 25 m down), `drawn`
 * into, its profile placed (24 receivers 2 m apart from x 26 m, an end shot a spacing past each end;
 * its edges `edges` where given, else the new profile's C-PML) and modeled by PAC's job. */
export async function modelProfile(request: APIRequestContext, name: string, drawn: (drawing: Drawing) => void, edges?: "stacey" | "none") {
  const begun = await request.post(`${API_URL}/modeling/drawings`, { data: { name, start: null } });
  expect(begun.status(), await begun.text()).toBe(201);
  const drawing = await begun.json();
  drawn(drawing.drawing);
  drawing.profile.receivers = { positions_m: Array.from({ length: 24 }, (_, i) => 26 + 2 * i), spacing_m: 2 };
  drawing.profile.shots = { ...drawing.profile.shots, positions_m: null, end_spacing_count: 1 };
  if (edges) drawing.profile.specfem2d.absorbing_boundary = edges;
  const posted = await request.post(`${API_URL}/jobs/modeling`, { data: { name, ...drawing, workers: 1 } });
  expect(posted.status(), await posted.text()).toBe(202);
  let job = await posted.json();
  // Queued behind the job that runs (PAC runs one at a time), then running.
  for (const deadline = Date.now() + 90_000; job.state === "queued" || job.state === "running"; ) {
    expect(Date.now(), "the profile modeled in time").toBeLessThan(deadline);
    await new Promise((resolve) => setTimeout(resolve, 250));
    job = await (await request.get(`${API_URL}/jobs/${job.id}`)).json();
  }
  expect(job.state, job.error ?? "").toBe("succeeded");
}
