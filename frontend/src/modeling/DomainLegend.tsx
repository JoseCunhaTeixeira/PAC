// What a section names of a SPECFEM2D run's domain in its legend, the Drawing page's chosen shot's
// and the Meshes tab's run's alike: its mesh's outer edge, its C-PML's layers, Stacey's absorbing
// edges and the ground the run computes past the model, each beside a piece of it drawn as on the
// section (modeling.css's domain-mark).

import { useId } from "react";
import { COLOR_MAPS } from "../plots/colormaps";
import { ColourStops } from "./SectionPlot";

// What the legend names, by its class on the section.
const DOMAIN_MARKS = [
  { kind: "outline", name: "Mesh outer edge" },
  { kind: "band", name: "C-PML absorbing layers" },
  { kind: "absorbing-edges", name: "Stacey absorbing edges" },
  { kind: "past-model", name: "Ground beyond the model" },
] as const;

/** The domain's marks the section shows: its outer edge (`outline`), its C-PML's layers (`band`),
 * Stacey's absorbing edges (`absorbingEdges`) and the ground its run computes past the model
 * (`pastModel`), each where drawn in view. The ground past the model, the ground's colours faded. */
export function DomainLegend({
  outline,
  band,
  absorbingEdges,
  pastModel,
}: {
  outline: boolean;
  band: boolean;
  absorbingEdges: boolean;
  pastModel: boolean;
}) {
  const shown = { outline, band, "absorbing-edges": absorbingEdges, "past-model": pastModel };
  // The ground's colours, its own gradient's id (an SVG reference takes letters and digits).
  const ground = `modeling-ground-${useId().replace(/[^A-Za-z0-9]/g, "")}`;
  return DOMAIN_MARKS.filter(({ kind }) => shown[kind]).map(({ kind, name }) => (
    <span key={kind}>
      <svg className="domain-mark" aria-hidden="true">
        {kind === "past-model" ? (
          <>
            <defs>
              <linearGradient id={ground} x1="0" y1="0" x2="1" y2="0">
                <ColourStops color={COLOR_MAPS.shear_velocity} />
              </linearGradient>
            </defs>
            <rect width="100%" height="100%" className={kind} fill={`url(#${ground})`} />
          </>
        ) : kind === "band" ? (
          <rect width="100%" height="100%" className={kind} />
        ) : (
          <line x1="0" y1="50%" x2="100%" y2="50%" className={kind} />
        )}
      </svg>
      {name}
    </span>
  ));
}
