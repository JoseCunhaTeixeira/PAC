// The SPECFEM2D tab: SPECFEM2D (what sigpipe finds) and its settings, a group each: the mesh
// (each shot's a section's: plane strain, the one geometry PAC runs), the domain's edges, the
// attenuation, the source's mechanism, and any other Par_file entry (a refused one said by its
// name). A CUDA build's GPU runs only runs without C-PML: the edges' choice carries a warning where
// it sends the runs to the CPU. Free edges carry one of their own (the waves come back). The
// profile is modeled by PAC's job, from the run bar; the Checks tab checks it first.

import { useState } from "react";
import { CpuIcon, CrossIcon } from "../../kit/icons";
import { Card, FieldError, NumberField, Refusals, SegmentedField, TextField } from "../../kit/kit";
import { pmlThicknessCaution, pointsPerWavelengthCaution, timeStepCaution } from "../cautions";
import { bound } from "../../kit/numbers";
import type { Refusal } from "../../api";
import { isWithin, refusedAt } from "../api";
import { cpuWarning, editProfile, parText, parValue } from "../edit";
import { Group } from "./Group";
import type {
  SchemaDrawingAndProfile as DrawingAndProfile,
  SchemaMachine as Machine,
  SchemaParFileEntry as ParFileEntry,
  SchemaSpecfem2D as Specfem2D,
} from "../../schema";

interface Props {
  drawing: DrawingAndProfile;
  machine: Machine | null;
  /** What the server refused of SPECFEM2D's settings, each reason at its place (drawingRefusalsOf). */
  refusals: Refusal[];
  onEdit(next: DrawingAndProfile, step?: "new" | "same"): void;
}

export function SpecfemPanel({ drawing, machine, refusals, onEdit }: Props) {
  const profile = drawing.profile;
  return (
    <div className="inspector">
      <Card title="Programs" icon={<CpuIcon size={17} />} hint="The SPECFEM2D that models the shots">
        {machine && <p className="note">{machine.specfem2d_check}</p>}
      </Card>
      <SpecfemSettings
        settings={profile.specfem2d}
        qualityFactor={profile.quality_factor}
        samplingFrequencyHz={profile.record.sampling_frequency_hz}
        machine={machine}
        refusals={refusals}
        onChange={(specfem2d) => onEdit(editProfile(drawing, { specfem2d }))}
      />
    </div>
  );
}

// What free edges are warned with.
const FREE_EDGES = "Waves reflect off the edges back into the records.";

function SpecfemSettings({
  settings,
  qualityFactor,
  samplingFrequencyHz,
  machine,
  refusals,
  onChange,
}: {
  settings: Specfem2D;
  /** The profile's, the ground's: null, an elastic profile. */
  qualityFactor: number | null;
  /** The records' sampling (Hz), a time step's measure. */
  samplingFrequencyHz: number;
  machine: Machine | null;
  refusals: Refusal[];
  onChange(next: Specfem2D): void;
}) {
  const set = (changes: Partial<Specfem2D>) => onChange({ ...settings, ...changes });
  const refused = (field: keyof Specfem2D) => refusedAt(refusals, ["profile", "specfem2d", field])[0];
  const pml = settings.absorbing_boundary === "c-pml";
  // What the server refuses of the settings with no field shown to say it (theirs as a whole, the
  // chosen shot's domain's), atop them; the fields shown: C-PML's under C-PML, attenuation's with
  // a Q; the other entries' under theirs.
  const fields: (keyof Specfem2D)[] = [
    "points_per_wavelength",
    "time_step_s",
    ...(pml ? (["pml_element_count", "max_pml_stretching", "pml_damping"] as const) : []),
    ...(qualityFactor !== null ? (["bulk_quality_factor", "standard_linear_solid_count"] as const) : []),
  ];
  const unsaid = refusedAt(
    refusals.filter((refusal) => !fields.some((field) => isWithin(refusal, ["profile", "specfem2d", field]))),
    ["profile", "specfem2d"],
  ).filter((reason) => !reason.startsWith(REFUSED_ENTRY));
  return (
    <>
      <Refusals reasons={unsaid} />
      <Group title="The mesh">
        <SegmentedField<Specfem2D["meshing"]>
          label="Meshing"
          title="Free-form fits any shape. In rows is often faster but cannot mesh every shape."
          value={settings.meshing}
          options={[
            { value: "free", label: "Free-form" },
            { value: "rows", label: "In rows" },
          ]}
          onChange={(meshing) => set({ meshing })}
        />
        <NumberField
          label="Points per wavelength"
          gt={0}
          takenOnLeave
          title="Mesh points per shortest S wavelength"
          value={settings.points_per_wavelength}
          error={refused("points_per_wavelength")}
          warning={pointsPerWavelengthCaution(settings.points_per_wavelength, machine?.validated_points_per_wavelength)}
          onChange={(points) => set({ points_per_wavelength: points })}
        />
        <NumberField
          label="Time step"
          unit="s"
          optional="the mesh's"
          gt={0}
          step={0.0001}
          takenOnLeave
          title="SPECFEM2D's time step"
          value={settings.time_step_s ?? Number.NaN}
          error={refused("time_step_s")}
          warning={timeStepCaution(settings.time_step_s ?? null, samplingFrequencyHz)}
          onChange={(timeStepS) => set({ time_step_s: bound(timeStepS) })}
        />
      </Group>

      <Group title="The domain's edges" note="Sides and bottom. The top is the free surface.">
        <SegmentedField<Specfem2D["absorbing_boundary"]>
          label="Absorbed by"
          title="What absorbs waves at the edges"
          warning={settings.absorbing_boundary === "none" ? FREE_EDGES : cpuWarning(settings, machine)}
          value={settings.absorbing_boundary}
          options={[
            { value: "c-pml", label: "C-PML" },
            { value: "stacey", label: "Stacey" },
            { value: "none", label: "Free" },
          ]}
          onChange={(absorbing_boundary) => set({ absorbing_boundary })}
        />
        {pml && (
          <>
            <NumberField
              label="Thickness"
              unit="elements"
              whole
              min={1}
              takenOnLeave
              title="Elements across each C-PML layer"
              value={settings.pml_element_count}
              error={refused("pml_element_count")}
              warning={pmlThicknessCaution(settings.pml_element_count, machine?.validated_pml_element_count)}
              onChange={(elements) => set({ pml_element_count: elements })}
            />
            <NumberField
              label="Stretch"
              min={1}
              takenOnLeave
              title="The layers' outer stretch (K_MAX_PML)"
              value={settings.max_pml_stretching}
              error={refused("max_pml_stretching")}
              onChange={(stretching) => set({ max_pml_stretching: stretching })}
            />
            <NumberField
              label="Damping"
              optional="auto"
              gt={0}
              takenOnLeave
              title="Divides the layers' damping"
              value={settings.pml_damping ?? Number.NaN}
              error={refused("pml_damping")}
              onChange={(damping) => set({ pml_damping: bound(damping) })}
            />
          </>
        )}
      </Group>

      <Group title="Attenuation">
        {qualityFactor !== null ? (
          <>
            <NumberField
              label="Qκ"
              optional="the profile's Q"
              gt={0}
              takenOnLeave
              title="Bulk quality factor"
              value={settings.bulk_quality_factor ?? Number.NaN}
              error={refused("bulk_quality_factor")}
              onChange={(qualityFactor) => set({ bulk_quality_factor: bound(qualityFactor) })}
            />
            <NumberField
              label="Standard linear solids"
              whole
              min={1}
              max={5}
              takenOnLeave
              title="N_SLS in the Par_file"
              value={settings.standard_linear_solid_count}
              error={refused("standard_linear_solid_count")}
              onChange={(count) => set({ standard_linear_solid_count: count })}
            />
          </>
        ) : (
          <p className="note">Elastic. Set Q in the Ground tab to attenuate.</p>
        )}
      </Group>

      <Group title="Source mechanism">
        <SegmentedField<Specfem2D["source_type"]>
          title="A force, or an explosion (pressure)"
          label="At the shot"
          value={settings.source_type}
          options={[
            { value: "vertical", label: "Vertical force" },
            { value: "horizontal", label: "Horizontal force" },
            { value: "explosion", label: "Explosion" },
          ]}
          onChange={(source_type) => set({ source_type })}
        />
      </Group>

      <ParEntries
        entries={settings.par_file_entries}
        refusals={refusals}
        onChange={(par_file_entries) => set({ par_file_entries })}
      />
    </>
  );
}

// What sigpipe's refusals of the entries begin with.
const REFUSED_ENTRY = "par_file_entries: ";

/** The other Par_file entries, each its name and value, and a new one's. */
function ParEntries({
  entries,
  refusals,
  onChange,
}: {
  entries: ParFileEntry[];
  refusals: Refusal[];
  onChange(next: ParFileEntry[]): void;
}) {
  const [draft, setDraft] = useState({ name: "", value: "" });
  const ready = draft.name.trim() !== "" && draft.value.trim() !== "";
  const add = () => {
    onChange([...entries, [draft.name.trim(), parValue(draft.value)]]);
    setDraft({ name: "", value: "" });
  };
  const edited = (index: number, entry: ParFileEntry) =>
    onChange(entries.map((given, i) => (i === index ? entry : given)));
  // Refused with the settings, each by its entry's name: one SPECFEM2D lacks, one the runs write,
  // one given twice.
  const refusedEntries = refusedAt(refusals, ["profile", "specfem2d"]).filter((reason) => reason.startsWith(REFUSED_ENTRY));
  return (
    <Group title="Other Par_file entries" note="Any other entry of SPECFEM2D's Par_file, written as given.">
      {entries.length > 0 && (
        <ol className="par-file">
          {entries.map(([name, value], i) => (
            <li key={i}>
              <TextField title="The Par_file parameter's name" label="Name" value={name} onChange={(next) => edited(i, [next, value])} />
              <TextField title="Its value, as in the Par_file" label="Value" value={parText(value)} onChange={(next) => edited(i, [name, parValue(next)])} />
              <button
                type="button"
                className="ghost icon"
                aria-label={`Remove ${name}`}
                onClick={() => onChange(entries.filter((_, j) => j !== i))}
              >
                <CrossIcon size={14} />
              </button>
            </li>
          ))}
        </ol>
      )}
      {refusedEntries.map((reason) => (
        <FieldError key={reason}>{reason.slice(REFUSED_ENTRY.length)}</FieldError>
      ))}
      <div className="par-draft">
        <label className="field">
          <span className="field-label">Name</span>
          <span className="field-control">
            <input
              value={draft.name}
              placeholder="interpol"
              spellCheck={false}
              onChange={(event) => setDraft({ ...draft, name: event.target.value })}
            />
          </span>
        </label>
        <label className="field">
          <span className="field-label">Value</span>
          <span className="field-control">
            <input
              value={draft.value}
              placeholder=".true."
              spellCheck={false}
              onChange={(event) => setDraft({ ...draft, value: event.target.value })}
              onKeyDown={(event) => event.key === "Enter" && ready && add()}
            />
          </span>
        </label>
        <button type="button" className="secondary" disabled={!ready} onClick={add}>
          Add the entry
        </button>
      </div>
    </Group>
  );
}
