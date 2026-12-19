// A made line as Modeling's Visualization reads it (pac.api.routers.lines): its model, from the
// line's own files (data/modeling/<drawing>/records/, never the drawing as edited since), and a
// shot's waves, a frame at a time; what the page shows of them.

import { COLOR_MAPS } from "../plots/colormaps";
import type { Bar } from "./SectionPlot";
import type {
  SchemaCompressionalVelocityPicture as CompressionalVelocityPicture,
  SchemaDensityPicture as DensityPicture,
  SchemaLineModel as LineModel,
  SchemaPreview as Preview,
  SchemaShearVelocityPicture as ShearVelocityPicture,
} from "../schema";

/** One of the painted grid's properties as a picture (views'): where its values lie, from
 * `start_m` to `end_m` along the line and `depth_m` down, its kind its values and their least and
 * greatest. */
export type GridPicture = ShearVelocityPicture | CompressionalVelocityPicture | DensityPicture;
/** A picture's values: a row a depth from the surface down, a column a position along the line,
 * null where a cell holds none. */
export type PictureValues = readonly (readonly (number | null)[])[];
/** A colour map: a colour for each place from 0 to 1. */
type ColorMap = (fraction: number) => [number, number, number];

/** What the model's view shows: a property of its grid, or a soil drawing's soils (the server's
 * views, the Drawing page's preview's). */
export type Shown = Preview["shown"];

/** What the model's view offers, each with its name: its velocities, its densities where the
 * grid holds them, its soils where a layer or a shape is one. */
export function offered(model: LineModel): { value: Shown; label: string }[] {
  return [
    { value: "shear_velocity" as const, label: "Vs" },
    { value: "compressional_velocity" as const, label: "Vp" },
    ...(model.density_picture ? [{ value: "density" as const, label: "Density" }] : []),
    ...(Object.keys(model.soil_colors).length > 0 ? [{ value: "soils" as const, label: "Soils" }] : []),
  ];
}

/** `shown`'s picture, its values, its colour map (its quantity's, COLOR_MAPS), its colour bar (none
 * where no cell holds the property) and how the pointer's readout names its value (`name`,
 * `unit`); null for the soils, or densities the grid does not hold. */
export function pictured(
  model: LineModel,
  shown: Shown,
): { picture: GridPicture; values: PictureValues; color: ColorMap; bar: Bar | null; name: string; unit: string } | null {
  const shownAs = (
    picture: GridPicture,
    values: PictureValues,
    color: ColorMap,
    [low, high]: [number | null, number | null],
    [name, unit]: [string, string],
  ) => ({
    picture,
    values,
    color,
    bar: low !== null && high !== null ? { low, high, label: `${name} (${unit})`, color } : null,
    name,
    unit,
  });
  if (shown === "shear_velocity") {
    const picture = model.shear_velocity_picture;
    return shownAs(
      picture,
      picture.shear_velocities_m_per_s,
      COLOR_MAPS.shear_velocity,
      [picture.min_shear_velocity_m_per_s, picture.max_shear_velocity_m_per_s],
      ["Vs", "m/s"],
    );
  }
  if (shown === "compressional_velocity") {
    const picture = model.compressional_velocity_picture;
    return shownAs(
      picture,
      picture.compressional_velocities_m_per_s,
      COLOR_MAPS.compressional_velocity,
      [picture.min_compressional_velocity_m_per_s, picture.max_compressional_velocity_m_per_s],
      ["Vp", "m/s"],
    );
  }
  const picture = shown === "density" ? model.density_picture : null;
  return (
    picture &&
    shownAs(
      picture,
      picture.densities_kg_per_m3,
      COLOR_MAPS.density,
      [picture.min_density_kg_per_m3, picture.max_density_kg_per_m3],
      ["Density", "kg/m³"],
    )
  );
}

/** The value of `values` (`picture`'s) in the cell holding the point `pointM` (m along the line,
 * m down from elevation 0); null off the grid, or where its cell holds none. */
export function valueAt(
  picture: Pick<GridPicture, "start_m" | "end_m" | "depth_m">,
  values: PictureValues,
  [xM, depthM]: [number, number],
): number | null {
  const rows = values.length;
  const columns = rows > 0 ? values[0].length : 0;
  const column = Math.floor(((xM - picture.start_m) / (picture.end_m - picture.start_m)) * columns);
  const row = Math.floor((depthM / picture.depth_m) * rows);
  if (column < 0 || column >= columns || row < 0 || row >= rows) return null;
  return values[row][column];
}

/** What erasing the line shown takes away: its records and its shots' waves, its drawing staying
 * where it has one (`drawn`); without one, its whole folder. While that is not known (null), what
 * may go at most. */
export function erasedNote(drawn: boolean | null): string {
  if (drawn === false)
    return "It has no drawing, so only a script can make it again. This permanently erases its whole folder in data/modeling. Its runs stay in Processing.";
  return drawn
    ? "This permanently erases its records and waves from data/modeling. Its drawing stays on the Drawing page, its runs in Processing."
    : "This permanently erases its records and waves from data/modeling, its whole folder if it has no drawing. Its runs stay in Processing.";
}
