// Each soil's colour, as sigpipe's figures draw it (sigpipe.figures.style: SOIL_TYPE_COLORS for
// the types, OWN_SOIL_COLORS in turn for the soils of their own properties), by sigpipe's names
// for soils (petro_model.soil_name: a type's value, or its own properties' sentence).

const TYPE_COLORS: Record<string, string> = {
  clay: "#8B5A2B",
  silt: "#C2B280",
  clayloam: "#A0522D",
  loam: "#6B6B3A",
  loamysand: "#D9B44A",
  cleansand: "#FFF1C1",
  sand: "#F2D57E",
  sandyclay: "#C2763C",
  sandyclayloam: "#8F7A3F",
  sandyloam: "#9E9A5A",
};
const OWN_COLORS = ["#4C78A8", "#72B7B2", "#B279A2", "#54A24B", "#E45756", "#79706E"];

/** Each soil among `names` with its colour, "" left out: the types first, in sigpipe's order,
 * then the soils of their own properties by name, each one of OWN_COLORS in turn (sigpipe's
 * soil_colors); those a legend lists. */
export function soilColors(names: Iterable<string>): Map<string, string> {
  const found = new Set(names);
  found.delete("");
  const types = Object.keys(TYPE_COLORS).filter((soil) => found.has(soil));
  const own = [...found].filter((soil) => !(soil in TYPE_COLORS)).sort();
  return new Map([
    ...types.map((soil): [string, string] => [soil, TYPE_COLORS[soil]]),
    ...own.map((soil, i): [string, string] => [soil, OWN_COLORS[i % OWN_COLORS.length]]),
  ]);
}
