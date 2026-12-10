import { tokens, withAlpha, type Theme } from "../theme";
import { COLOR_MAPS } from "./colormaps";
import type { SchemaPartState as PartState, SchemaStatus as Status, SchemaUse as Use } from "../schema";

// The plots' colours, both apps'. The page's tokens (theme.ts's tokens): the states (pass green,
// note yellow, fail red, none grey, as the page's badges), the warning's orange, one series (blue)
// for values and the shots a window stacks, a pick by hand's indigo, the text's; their shades
// laid over a plot, each theme's alpha. The plot's own, chosen for its surface in each theme: its
// grid, limits and references, what is out of a window's reach, what is selected or pointed at,
// and the chains' categorical colours in a fixed order.
export function vizPalette(theme: Theme) {
  const dark = theme === "dark";
  const page = tokens(theme);
  const status: Record<Status, string> = { pass: page.ok, note: page.note, fail: page.bad, none: page.none };
  const series = page.blue;
  const hand = page.accent;
  return {
    status,
    hand,
    /** A cell's part, by its state. */
    part: (state: PartState) => (state === "hand" ? hand : status[state]),
    series,
    seriesSoft: withAlpha(series, dark ? 0.28 : 0.18),
    // The models' spread around their curve, drawn in the curve's red.
    modeledSoft: withAlpha(page.bad, dark ? 0.3 : 0.2),
    // How a window uses a shot: stacked, stacked with some traces left out, or left out (why).
    use: {
      used: series,
      part: series,
      excluded: status.fail,
      failed: status.fail,
      inside: dark ? "#6b6f78" : "#a9abb2",
      near: dark ? "#6b6f78" : "#a9abb2",
      far: dark ? "#6b6f78" : "#a9abb2",
      traces: page.warn,
    } satisfies Record<Use, string>,
    fail: status.fail,
    warn: page.warn,
    band: withAlpha(page.ok, dark ? 0.16 : 0.1),
    reach: withAlpha(series, dark ? 0.12 : 0.08),
    limit: dark ? "#9a988f" : "#898781",
    grid: dark ? "#2a2c31" : "#ecebe6",
    reference: dark ? "#3a3d44" : "#e4e4e8", // a total a value is read against (the model's depth)
    faint: dark ? "#3a3d44" : "#e4e4e8",
    ink: page.text,
    muted: page.textMuted,
    selected: dark ? "rgba(255, 255, 255, 0.08)" : "rgba(15, 15, 20, 0.05)",
    // A selected one's edge, the text's as a rail's.
    selectedEdge: page.text,
    hover: dark ? "rgba(255, 255, 255, 0.28)" : "rgba(11, 11, 11, 0.22)",
    // The profile's U and interfaces, each in its section's colours (afmhot, purples).
    uncertainty: `rgb(${COLOR_MAPS.shear_velocity_std(dark ? 0.6 : 0.65).join(", ")})`,
    interfaces: `rgb(${COLOR_MAPS.interface_fraction(dark ? 0.55 : 0.8).join(", ")})`,
    // The first, the series'.
    chains: [
      series,
      ...(dark
        ? ["#e06a3a", "#22b07d", "#d4a017", "#e0689a", "#3fa33f", "#9a8cf0", "#ef7a7a"]
        : ["#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]),
    ],
  };
}

export type VizPalette = ReturnType<typeof vizPalette>;
