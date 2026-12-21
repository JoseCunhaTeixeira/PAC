// A drawing's doubtful values: a sign by the field, its words on hover. Nothing is refused here
// (the server refuses what cannot be); these say what is most likely a typo.

import { sameTime } from "../kit/numbers";

/** Water's density (kg/m³): no ground is lighter. */
const WATER_DENSITY_KG_PER_M3 = 1_000;
/** Denser than this (kg/m³), no common rock. */
const DENSEST_COMMON_ROCK_KG_PER_M3 = 5_000;
/** The most equal spheres one sphere can touch. */
const MOST_EQUAL_SPHERE_CONTACTS = 12;
/** Under this Q, waves fade within two wavelengths (to e^(−2π/Q), under 5 %). */
const FADING_QUALITY_FACTOR = 2;
/** From this Q on, as good as elastic over a profile's wavelengths, and slower to run. */
const ELASTIC_QUALITY_FACTOR = 10_000;
/** Above this sampling (Hz), a run steps at the samples' pace: long, and its records big. */
const MOST_SAMPLING_FREQUENCY_HZ = 20_000;
/** Above these, a run's cost grows for little gained. */
const MOST_POINTS_PER_WAVELENGTH = 20;
const MOST_PML_ELEMENT_COUNT = 20;

/** A model deeper than it is wide (`spanM`, m). */
export function depthCaution(depthM: number, spanM: [number, number]): string | undefined {
  return depthM > spanM[1] - spanM[0] ? "Deeper than the model is wide" : undefined;
}

export function densityCaution(densityKgPerM3: number): string | undefined {
  if (densityKgPerM3 < WATER_DENSITY_KG_PER_M3) return "Lighter than water";
  if (densityKgPerM3 > DENSEST_COMMON_ROCK_KG_PER_M3) return "Denser than common rocks";
  return undefined;
}

/** A soil's coordination number (contacts a grain). */
export function coordinationNumberCaution(coordinationNumber: number): string | undefined {
  return coordinationNumber > MOST_EQUAL_SPHERE_CONTACTS
    ? `Above ${MOST_EQUAL_SPHERE_CONTACTS}, more than equal spheres can touch`
    : undefined;
}

/** The profile's Q (null: elastic). */
export function qualityFactorCaution(qualityFactor: number | null): string | undefined {
  if (qualityFactor === null || !Number.isFinite(qualityFactor)) return undefined;
  if (qualityFactor < FADING_QUALITY_FACTOR) return `Below ${FADING_QUALITY_FACTOR}, waves fade within two wavelengths`;
  if (qualityFactor >= ELASTIC_QUALITY_FACTOR) return "As good as elastic, and slower: leave it empty";
  return undefined;
}

export function samplingCaution(samplingFrequencyHz: number): string | undefined {
  return samplingFrequencyHz > MOST_SAMPLING_FREQUENCY_HZ
    ? `Above ${MOST_SAMPLING_FREQUENCY_HZ / 1_000} kHz, long runs and big records`
    : undefined;
}

/** SPECFEM2D's points per wavelength, under what sigpipe's checks validated (`validated`;
 * undefined: not known yet) or many. */
export function pointsPerWavelengthCaution(points: number, validated: number | undefined): string | undefined {
  if (validated !== undefined && points < validated) return `Under ${validated}, not validated`;
  if (points > MOST_POINTS_PER_WAVELENGTH) return `Above ${MOST_POINTS_PER_WAVELENGTH}, long to run`;
  return undefined;
}

/** C-PML's thickness (elements), under what sigpipe's checks validated or many. */
export function pmlThicknessCaution(elementCount: number, validated: number | undefined): string | undefined {
  if (validated !== undefined && elementCount < validated) return `Under ${validated}, not validated`;
  if (elementCount > MOST_PML_ELEMENT_COUNT) return `Above ${MOST_PML_ELEMENT_COUNT}, long to run`;
  return undefined;
}

/** SPECFEM2D's time step (null: the mesh's) over a record's sample: refused above the mesh's
 * stable one, else cut to a whole fraction of a sample, a sample itself. */
export function timeStepCaution(timeStepS: number | null, samplingFrequencyHz: number): string | undefined {
  const sampleS = 1 / samplingFrequencyHz;
  return timeStepS !== null && timeStepS > sampleS && !sameTime(timeStepS, sampleS)
    ? "Over a sample: refused or cut to one"
    : undefined;
}
