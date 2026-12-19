// A made line as Modeling's Visualization reads it (pac.api.routers.lines): its model, from the
// line's own files (data/modeling/<drawing>/records/, never the drawing as edited since), and a
// shot's waves, a frame at a time; what the page shows of them. A ground's views (a made line's
// model, a drawing on the Drawing page): their pictures and what the pointer reads on them.

import { num } from "../kit/numbers";
import { COLOR_MAPS } from "../plots/colormaps";
import { valueColor } from "./colors";
import type { Bar } from "./SectionPlot";
import type {
  SchemaCompressionalVelocityPicture as CompressionalVelocityPicture,
  SchemaDensityPicture as DensityPicture,
  SchemaElastic as Elastic,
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

/** A ground's pictures, a property each: a made line's model's (its densities null where its grid
 * holds none), a drawing's preview's (the view's alone, the others null). */
type Pictures = {
  shear_velocity_picture: ShearVelocityPicture | null;
  compressional_velocity_picture: CompressionalVelocityPicture | null;
  density_picture: DensityPicture | null;
};

/** A property shown: its picture, its values, its colour map (its quantity's, COLOR_MAPS), its
 * colour bar (none where no cell holds the property) and how the pointer's readout names its value
 * (`name`, `unit`). */
export type ShownPicture = { picture: GridPicture; values: PictureValues; color: ColorMap; bar: Bar | null; name: string; unit: string };

/** Each view's name, on its switch and before its value under the pointer. */
const VIEW_NAMES: Record<Shown, string> = { shear_velocity: "Vs", compressional_velocity: "Vp", density: "Density", soils: "Soils" };

const named = (views: Shown[]) => views.map((value) => ({ value, label: VIEW_NAMES[value] }));

/** What the model's view offers, each with its name: its velocities, its densities where the
 * grid holds them, its soils where a layer or a shape is one. */
export function offered(model: LineModel): { value: Shown; label: string }[] {
  return named([
    "shear_velocity",
    "compressional_velocity",
    ...(model.density_picture ? ["density" as const] : []),
    ...(Object.keys(model.soil_colors).length > 0 ? ["soils" as const] : []),
  ]);
}

/** What a drawing's view offers on the Drawing page, each with its name: its velocities and its
 * densities (a drawing holds them all), its soils where it `hasSoils`. */
export function drawingViews(hasSoils: boolean): { value: Shown; label: string }[] {
  return named(["shear_velocity", "compressional_velocity", "density", ...(hasSoils ? ["soils" as const] : [])]);
}

/** The view a drawing shows: the one `asked` (the address's) where it offers it; else its soils
 * where it `hasSoils`, else its Vs. */
export function drawingView(hasSoils: boolean, asked: string | null): Shown {
  return drawingViews(hasSoils).find((view) => view.value === asked)?.value ?? (hasSoils ? "soils" : "shear_velocity");
}

/** `shown`'s picture of `model` (ShownPicture); null for the soils, or a picture `model` does not
 * hold (densities its grid does not, a view the preview was not asked). */
export function pictured(model: Pictures, shown: Shown): ShownPicture | null {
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
    return (
      picture &&
      shownAs(
        picture,
        picture.shear_velocities_m_per_s,
        COLOR_MAPS.shear_velocity,
        [picture.min_shear_velocity_m_per_s, picture.max_shear_velocity_m_per_s],
        [VIEW_NAMES.shear_velocity, "m/s"],
      )
    );
  }
  if (shown === "compressional_velocity") {
    const picture = model.compressional_velocity_picture;
    return (
      picture &&
      shownAs(
        picture,
        picture.compressional_velocities_m_per_s,
        COLOR_MAPS.compressional_velocity,
        [picture.min_compressional_velocity_m_per_s, picture.max_compressional_velocity_m_per_s],
        [VIEW_NAMES.compressional_velocity, "m/s"],
      )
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
      [VIEW_NAMES.density, "kg/m³"],
    )
  );
}

/** The property `preview` pictures: the view it was asked, the soils' its Vs. */
export function picturedProperty(preview: Pick<Preview, "shown"> | null): Exclude<Shown, "soils"> {
  return !preview || preview.shown === "soils" ? "shear_velocity" : preview.shown;
}

/** An elastic part's colour as the section paints its cells: its value of the property
 * pictured (`property`, `shown` its picture), in that picture's colours from its least to its
 * greatest; its least's colour until a picture comes. */
export function elasticColor(material: Elastic, property: Exclude<Shown, "soils">, shown: ShownPicture | null): string {
  const value =
    property === "compressional_velocity"
      ? material.compressional_velocity_m_per_s
      : property === "density"
        ? material.density_kg_per_m3
        : material.shear_velocity_m_per_s;
  return valueColor(value, shown?.bar?.low ?? null, shown?.bar?.high ?? null, COLOR_MAPS[property]);
}

/** What the pointer at `pointM` (m along the line, m down from elevation 0) reads of the property
 * `shown`: its value in the cell there, by its name and unit ("Vp 1 200 m/s"); nothing off the
 * grid, where the cell holds none, or nothing shown. */
export function shownReadout(shown: ShownPicture | null, pointM: [number, number] | null): string[] {
  const value = shown && pointM ? valueAt(shown.picture, shown.values, pointM) : null;
  return shown && value !== null ? [`${shown.name} ${num(value)} ${shown.unit}`] : [];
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
