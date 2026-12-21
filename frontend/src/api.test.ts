import { afterEach, expect, it, vi } from "vitest";
import { fetchJson, profileLabel, Refused } from "./api";

afterEach(() => vi.unstubAllGlobals());

it("says a refused body's reasons, each at its place past the body", () => {
  const refused = new Refused(422, [
    { loc: ["body", "processing", "windowing", "receiver_count"], msg: "Input should be greater than 1" },
    { loc: ["body"], msg: "Value error, no shot" },
  ]);

  expect(refused.message).toBe("processing.windowing.receiver_count: Input should be greater than 1; Value error, no shot");
});

it("refuses a failed answer with what the server detailed, and whether only Measure saves it", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response(JSON.stringify({ detail: "Not measured", needs_measuring: true }), { status: 404 })),
  );

  const refused = await fetchJson("/somewhere").catch((error: unknown) => error);

  expect(refused).toBeInstanceOf(Refused);
  expect(refused).toMatchObject({ status: 404, message: "Not measured", needsMeasuring: true });
});

it("takes an answer with no body, as a message accepted (202) answers, for none", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status: 202 })));

  await expect(fetchJson("/somewhere", { method: "POST" })).resolves.toBeUndefined();
});

it("labels a profile by its records: a synthetic one marked so, one whose records are gone said so", () => {
  expect(profileLabel("profile", "field")).toBe("profile");
  expect(profileLabel("profile", "synthetic")).toBe("profile · synthetic");
  expect(profileLabel("profile", null)).toBe("profile · records gone");
});
