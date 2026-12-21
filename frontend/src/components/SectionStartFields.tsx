import { NumberField, type SegmentOption, SegmentedField } from "../kit/kit";
import type { SchemaSectionStart as SectionStart } from "../schema";

// A drawing over a run's inverted section, as Model this section (Processing's Visualization) and
// the Drawing page's new drawing ask it: the section raw or smoothed, and the one density of its
// cells (none until typed: an inversion does not tell it).

/** What a drawing over a run's section is begun with, the run aside. */
export type SectionChoices = Omit<SectionStart, "folder">;

const SECTION_KINDS: SegmentOption<"raw" | "smoothed">[] = [
  { value: "raw", label: "Raw", title: "A column per window" },
  { value: "smoothed", label: "Smoothed", title: "Smoothed along the profile" },
];

/** The section's fields: raw or smoothed, and its cells' one density. */
export function SectionStartFields({ choices, onChange }: { choices: SectionChoices; onChange(choices: SectionChoices): void }) {
  return (
    <>
      <SegmentedField
        label="Section"
        value={choices.lateral_smoothing ? "smoothed" : "raw"}
        options={SECTION_KINDS}
        onChange={(kind) => onChange({ ...choices, lateral_smoothing: kind === "smoothed" })}
        title="The section's Vs, Vp with it"
      />
      <NumberField
        label="Density"
        unit="kg/m³"
        value={choices.density_kg_per_m3}
        onChange={(densityKgPerM3) => onChange({ ...choices, density_kg_per_m3: densityKgPerM3 })}
        gt={0}
        step={100}
        title={"One density in every cell\nThe inversion does not tell it"}
      />
    </>
  );
}
