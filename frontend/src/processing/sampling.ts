// The inversion's sampling, as the seismic inversion page's fields bound it.
import type { SchemaInversionDefaults as InversionDefaults } from "../schema";

/** The fewest iterations a chain may run: a kept model's after the burn-in given, else sigpipe's
 * own fewest, its burn-in a quarter of the iterations (`defaults`, GET /inversion/defaults). */
export function fewestIterations(
  burnInCount: number | null,
  defaults: Pick<InversionDefaults, "iterations_per_kept_model" | "fewest_iteration_count">,
): number {
  return burnInCount === null ? defaults.fewest_iteration_count : burnInCount + defaults.iterations_per_kept_model;
}
