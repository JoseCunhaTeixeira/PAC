import { describe, expect, it } from "vitest";
import { domainMarksShown, pastModelM } from "./model";
import type { SchemaShotDomain as ShotDomain } from "../schema";

// A shot's domain over a model 0 to 100 m along the profile, 30 m deep: its mesh 10 m past each
// side and down to 40 m, its absorbing layers 4 m inside its outer edge.
const DOMAIN: ShotDomain = {
  left_m: -10,
  right_m: 110,
  bottom_m: -40,
  absorbing_left_m: -6,
  absorbing_right_m: 106,
  absorbing_bottom_m: -36,
  half_space_top_m: [],
};
const PAST = pastModelM(DOMAIN, [0, 100], 30);

describe("the domain's marks a section's legend names", () => {
  it("names none the view shows not: the model alone, its surface the outer edge's only part there", () => {
    const shownM = { xM: [0, 100] as [number, number], depthM: [0, 30] as [number, number] };
    expect(domainMarksShown(DOMAIN, "c-pml", PAST, 30, shownM)).toEqual({ outline: false, band: false, absorbingEdges: false, past: false });
  });

  it("names each the view reaches: zoomed out, all; past the right side only, its pieces there", () => {
    const wide = { xM: [-20, 120] as [number, number], depthM: [-5, 50] as [number, number] };
    expect(domainMarksShown(DOMAIN, "c-pml", PAST, 30, wide)).toEqual({ outline: true, band: true, absorbingEdges: false, past: true });
    expect(domainMarksShown(DOMAIN, "stacey", PAST, 30, wide)).toEqual({ outline: true, band: false, absorbingEdges: true, past: true });
    const right = { xM: [90, 103] as [number, number], depthM: [0, 30] as [number, number] };
    expect(domainMarksShown(DOMAIN, "c-pml", PAST, 30, right)).toEqual({ outline: false, band: false, absorbingEdges: false, past: true });
  });
});
