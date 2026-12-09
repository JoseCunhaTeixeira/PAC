// A made line as Modeling's Visualization reads it (masw.api.routers.lines): its model, from the
// line's own files (data/modeling/<drawing>/records/, never the drawing as edited since), and a
// shot's waves watched, a frame at a time; what the page shows of them.

import { cividis } from "../components/colormaps";
import { soilColors } from "../components/soils";
import {
  type CompressionalVelocityPicture,
  type DensityPicture,
  type GridPicture,
  type Point,
  type Shapes,
  SOIL_NAMES,
  type SoilProperties,
  type SoilType,
  type ShearVelocityPicture,
} from "./model";
import type { Bar } from "./SectionPlot";

/** A made line's model (PAC's LineModel): its drawing (`shapes`); each region's curve as sampled
 * (`curves_m`, in the regions' order), its surface and water table as drawn (null: none); the
 * grid it paints, a picture a property (no densities where it holds none); its receivers' and
 * shots' positions (m along the line) and depths (m below the surface where each stands); and
 * the record each shot made (its file's name, in the shots' order). */
export interface LineModel {
  shapes: Shapes;
  curves_m: Point[][];
  surface_curve_m: Point[] | null;
  water_table_curve_m: Point[] | null;
  shear_velocity_picture: ShearVelocityPicture;
  compressional_velocity_picture: CompressionalVelocityPicture;
  density_picture: DensityPicture | null;
  receiver_positions_m: number[];
  receiver_depths_m: number[];
  shot_positions_m: number[];
  shot_depths_m: number[];
  shot_records: string[];
}

/** What the model's view shows: a property of its grid, or a soil drawing's soils. */
export type Shown = "shear_velocity" | "compressional_velocity" | "density" | "soils";

/** What the model's view offers, each with its name: its velocities, its densities where the
 * grid holds them, its soils where a region is one. */
export function offered(model: LineModel): { value: Shown; label: string }[] {
  return [
    { value: "shear_velocity" as const, label: "Vs" },
    { value: "compressional_velocity" as const, label: "Vp" },
    ...(model.density_picture ? [{ value: "density" as const, label: "Density" }] : []),
    ...(soilsOf(model).size > 0 ? [{ value: "soils" as const, label: "Soils" }] : []),
  ];
}

/** `shown`'s picture and its colour bar (cividis, as the Draw page paints Vs; none where no cell
 * holds the property); null for the soils, or densities the grid does not hold. */
export function pictured(model: LineModel, shown: Shown): { picture: GridPicture; bar: Bar | null } | null {
  const bar = (low: number | null, high: number | null, label: string): Bar | null =>
    low !== null && high !== null ? { low, high, label, color: cividis } : null;
  if (shown === "shear_velocity") {
    const picture = model.shear_velocity_picture;
    return { picture, bar: bar(picture.min_shear_velocity_m_per_s, picture.max_shear_velocity_m_per_s, "Vs (m/s)") };
  }
  if (shown === "compressional_velocity") {
    const picture = model.compressional_velocity_picture;
    return {
      picture,
      bar: bar(picture.min_compressional_velocity_m_per_s, picture.max_compressional_velocity_m_per_s, "Vp (m/s)"),
    };
  }
  const picture = shown === "density" ? model.density_picture : null;
  return picture && { picture, bar: bar(picture.min_density_kg_per_m3, picture.max_density_kg_per_m3, "Density (kg/m³)") };
}

/** A soil as sigpipe names it (petro_model.soil_name), the key of its colour: its type's, or its
 * own properties' sentence (each soil of its own properties its own name). */
export function soilKey(soil: SoilType | SoilProperties): string {
  if (typeof soil === "string") return soil;
  // As Python's format "g": six significant digits.
  const g = (value: number) => String(Number(value.toPrecision(6)));
  return (
    `own soil (sand ${g(soil.sand_fraction)}, clay ${g(soil.clay_fraction)}, porosity ${g(soil.porosity)}, ` +
    `alpha ${g(soil.van_genuchten_alpha_per_m)}, n ${g(soil.van_genuchten_n)}, residual ${g(soil.residual_water_content)})`
  );
}

/** The soil named `key` (soilKey) as the page says it: its type's name, or its own properties'
 * sentence. */
export function soilLabel(key: string): string {
  return SOIL_NAMES[key as SoilType] ?? key.charAt(0).toUpperCase() + key.slice(1);
}

/** The soils of the model's regions, each with its colour as sigpipe's figures draw it
 * (soilColors), in a legend's order. */
export function soilsOf(model: LineModel): Map<string, string> {
  return soilColors(
    model.shapes.regions.flatMap((region) => (region.material.kind === "soil" ? [soilKey(region.material.soil)] : [])),
  );
}

/** A shot's waves watched, without their frames (PAC's WavefieldAxes): their grid's columns
 * (`positions_m`, m along the line, increasing) and rows (`elevations_m`, m, from the top down:
 * the section's top at 0), and each frame's time in the shot's record (`times_s`, s),
 * `frame_count` of them. */
export interface WavefieldAxes {
  positions_m: number[];
  elevations_m: number[];
  times_s: number[];
  frame_count: number;
}

/** One frame of a shot's waves (PAC's WavefieldFrame): its time in the shot's record (s), and
 * the ground's motion on the view's grid, a row a list, scaled as the view is (1 its clip level,
 * its louder points beyond), null above the surface; vertical downward positive, horizontal
 * toward the line's increasing positions. */
export interface WavefieldFrame {
  time_s: number;
  vertical_amplitudes: (number | null)[][];
  horizontal_amplitudes: (number | null)[][];
}
