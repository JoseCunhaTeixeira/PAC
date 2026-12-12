// A made line as Modeling's Visualization reads it (pac.api.routers.lines): its model, from the
// line's own files (data/modeling/<drawing>/records/, never the drawing as edited since), and a
// shot's waves, a frame at a time; what the page shows of them.

import { COLOR_MAPS } from "../plots/colormaps";
import type { Bar } from "./SectionPlot";
import type {
  SchemaCompressionalVelocityPicture as CompressionalVelocityPicture,
  SchemaDensityPicture as DensityPicture,
  SchemaLineModel as LineModel,
  SchemaShearVelocityPicture as ShearVelocityPicture,
} from "../schema";
import { AXES } from "../plots/plotDraw";

/** One of the painted grid's properties as a picture (views'): a PNG of grey levels, a pixel a
 * cell, the surface on top, from `start_m` to `end_m` along the line and `depth_m` down, grey
 * from the property's least (black) to its greatest (white), transparent where a cell holds
 * none. */
export type GridPicture = ShearVelocityPicture | CompressionalVelocityPicture | DensityPicture;
/** A colour map: a colour for each place from 0 to 1. */
type ColorMap = (fraction: number) => [number, number, number];

/** What the model's view shows: a property of its grid, or a soil drawing's soils. */
export type Shown = "shear_velocity" | "compressional_velocity" | "density" | "soils";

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

/** `shown`'s picture, its colour map (its quantity's, COLOR_MAPS) and its colour bar (none where
 * no cell holds the property); null for the soils, or densities the grid does not hold. */
export function pictured(
  model: LineModel,
  shown: Shown,
): { picture: GridPicture; color: ColorMap; bar: Bar | null } | null {
  const shownAs = (picture: GridPicture, color: ColorMap, low: number | null, high: number | null, label: string) => ({
    picture,
    color,
    bar: low !== null && high !== null ? { low, high, label, color } : null,
  });
  if (shown === "shear_velocity") {
    const picture = model.shear_velocity_picture;
    return shownAs(picture, COLOR_MAPS.shear_velocity, picture.min_shear_velocity_m_per_s, picture.max_shear_velocity_m_per_s, AXES.shearVelocity);
  }
  if (shown === "compressional_velocity") {
    const picture = model.compressional_velocity_picture;
    return shownAs(
      picture,
      COLOR_MAPS.compressional_velocity,
      picture.min_compressional_velocity_m_per_s,
      picture.max_compressional_velocity_m_per_s,
      "Vp (m/s)",
    );
  }
  const picture = shown === "density" ? model.density_picture : null;
  return picture && shownAs(picture, COLOR_MAPS.density, picture.min_density_kg_per_m3, picture.max_density_kg_per_m3, "Density (kg/m³)");
}
