// The seismic inversion's prior and chains' effort, as sigpipe's objects (objects.inversion): the
// layers the data choose (FreeLayers) or those given (FixedLayers, top down, the half-space last
// with no thickness), both with the Vs drop allowed and Vp/Vs; and the given layers' edits, a
// layer above the half-space copied below itself, added, removed or moved.

export interface LayerPrior {
  min_shear_velocity_m_per_s: number;
  max_shear_velocity_m_per_s: number;
  fixed_shear_velocity_m_per_s: number | null; // fixed at this value: not sampled
  min_thickness_m: number | null; // the half-space: none
  max_thickness_m: number | null;
  fixed_thickness_m: number | null; // fixed at this value: not sampled
}

/** What both layerings share. */
export interface Prior {
  max_shear_velocity_drop_fraction: number; // a fraction: 0 never, 1 any
  compressional_to_shear_ratio: number;
}

/** The layers the data choose, within these bounds; a bound none is found from the curves. */
export interface FreeLayers extends Prior {
  layering: "free";
  min_shear_velocity_m_per_s: number | null;
  max_shear_velocity_m_per_s: number | null;
  min_depth_m: number | null;
  max_depth_m: number | null;
  max_layer_count: number;
}

/** The layers given, top down, the half-space last. */
export interface FixedLayers extends Prior {
  layering: "fixed";
  layers: LayerPrior[];
}

export type AnyPrior = FreeLayers | FixedLayers;

export interface Sampling {
  iteration_count: number;
  burn_in_count: number;
  chain_count: number;
}

/** A copy of layer `i` (above the half-space), just below it. */
export function copied(layers: LayerPrior[], i: number): LayerPrior[] {
  return [...layers.slice(0, i + 1), layers[i], ...layers.slice(i + 1)];
}

/** A layer added just above the half-space: a copy of the one there, or `fallback` with none. */
export function added(
  layers: LayerPrior[],
  fallback: LayerPrior,
): LayerPrior[] {
  const last = layers.length - 2;
  if (last >= 0) return copied(layers, last);
  return [fallback, ...layers.slice(-1)];
}

/** Layer `i` (above the half-space) removed. */
export function removed(layers: LayerPrior[], i: number): LayerPrior[] {
  return layers.filter((_, k) => k !== i);
}

/** Layer `from` moved to place `to`, both above the half-space. */
export function moved(
  layers: LayerPrior[],
  from: number,
  to: number,
): LayerPrior[] {
  const next = [...layers];
  const [one] = next.splice(from, 1);
  next.splice(to, 0, one);
  return next;
}
