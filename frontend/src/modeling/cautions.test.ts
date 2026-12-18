import { describe, expect, test } from "vitest";
import {
  coordinationNumberCaution,
  densityCaution,
  depthCaution,
  pmlThicknessCaution,
  pointsPerWavelengthCaution,
  qualityFactorCaution,
  samplingCaution,
  timeStepCaution,
} from "./cautions";

describe("a drawing's doubtful values", () => {
  test("a model deeper than it is wide", () => {
    expect(depthCaution(30, [0, 100])).toBeUndefined();
    expect(depthCaution(100, [0, 100])).toBeUndefined();
    expect(depthCaution(101, [0, 100])).toBe("Deeper than the model is wide");
  });

  test("a density lighter than water or denser than common rocks", () => {
    expect(densityCaution(1_800)).toBeUndefined();
    expect(densityCaution(999)).toBe("Lighter than water");
    expect(densityCaution(5_001)).toBe("Denser than common rocks");
  });

  test("more contacts a grain than equal spheres can have", () => {
    expect(coordinationNumberCaution(12)).toBeUndefined();
    expect(coordinationNumberCaution(13)).toBe("Above 12, more than equal spheres can touch");
  });

  test("a Q whose waves fade at once, or as good as elastic; elastic said by none", () => {
    expect(qualityFactorCaution(null)).toBeUndefined();
    expect(qualityFactorCaution(30)).toBeUndefined();
    expect(qualityFactorCaution(1.9)).toBe("Below 2, waves fade within two wavelengths");
    expect(qualityFactorCaution(10_000)).toBe("As good as elastic, and slower: leave it empty");
  });

  test("records sampled above 20 kHz", () => {
    expect(samplingCaution(20_000)).toBeUndefined();
    expect(samplingCaution(20_001)).toBe("Above 20 kHz, long runs and big records");
  });

  test("points per wavelength and C-PML's thickness: under what sigpipe validated, or many", () => {
    expect(pointsPerWavelengthCaution(5, 5)).toBeUndefined();
    expect(pointsPerWavelengthCaution(4.5, 5)).toBe("Under 5, not validated");
    expect(pointsPerWavelengthCaution(4.5, undefined)).toBeUndefined();
    expect(pointsPerWavelengthCaution(21, 5)).toBe("Above 20, long to run");
    expect(pmlThicknessCaution(4, 4)).toBeUndefined();
    expect(pmlThicknessCaution(3, 4)).toBe("Under 4, not validated");
    expect(pmlThicknessCaution(21, 4)).toBe("Above 20, long to run");
  });

  test("a time step over a record's sample: the mesh's or a sample's own, none", () => {
    expect(timeStepCaution(null, 1_000)).toBeUndefined();
    expect(timeStepCaution(0.001, 1_000)).toBeUndefined();
    expect(timeStepCaution(0.002, 1_000)).toBe("Over a sample: refused or cut to one");
  });
});
