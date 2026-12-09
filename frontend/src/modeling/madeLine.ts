// A made line as Modeling's Visualization reads it (masw.api.routers.lines): its model, from the
// line's own files (data/modeling/<drawing>/records/, never the drawing as edited since), and a
// shot's waves watched, a frame at a time; what the page shows of them.

import { cividis } from "../components/colormaps";
import {
  type CompressionalVelocityPicture,
  type DensityPicture,
  type GridPicture,
  type Point,
  type Shapes,
  SOIL_NAMES,
  type SoilType,
  type ShearVelocityPicture,
} from "./model";
import type { Bar } from "./SectionPlot";

/** A made line's model (PAC's LineModel): its drawing (`shapes`); each region's soil as sigpipe
 * names it (`soil_names`, in the regions' order; null: a region of no soil) and their legend
 * (`soil_colors`: each soil's colour as sigpipe's figures draw it, in the legend's order); each
 * region's curve as sampled (`curves_m`, in the regions' order), its surface and water table as
 * drawn (null: none); the grid it paints, a picture a property (no densities where it holds
 * none); its receivers' and shots' positions (m along the line) and depths (m below the surface
 * where each stands); and the record each shot made (its file's name, in the shots' order). */
export interface LineModel {
  shapes: Shapes;
  soil_names: (string | null)[];
  soil_colors: Record<string, string>;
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
    ...(Object.keys(model.soil_colors).length > 0 ? [{ value: "soils" as const, label: "Soils" }] : []),
  ];
}

/** `shown`'s picture and its colour bar (cividis, as the Computing page paints Vs; none where no
 * cell holds the property); null for the soils, or densities the grid does not hold. */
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

/** The soil sigpipe names `name` as the page says it: a type by the Computing page's name, a soil
 * of its own properties by sigpipe's sentence. */
export function soilLabel(name: string): string {
  return SOIL_NAMES[name as SoilType] ?? name.charAt(0).toUpperCase() + name.slice(1);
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
