// SPECFEM2D's settings, a group each: the mesh, the domain's edges, the attenuation, the source's
// mechanism, and any other Par_file entry (a refused one said by its name). A CUDA build's GPU
// runs only plane-strain runs without C-PML: the two choices that say so on hover carry a warning
// where the settings send the runs to the CPU. Free edges carry one of their own (the waves come
// back), and the meshing one where the line checked runs long, its time told meshed either way.

import { useState } from "react";
import { CrossIcon } from "../../kit/icons";
import { FieldError, NumberField, SegmentedField, TextField } from "../../kit/kit";
import { bound } from "../../kit/numbers";
import { refusedAt, type Refusal } from "../api";
import { cpuWarnings, parText, parValue, withGeometry } from "../edit";
import { Group } from "./Group";
import type {
  SchemaMachine as Machine,
  SchemaParFileEntry as ParFileEntry,
  SchemaSpecfem2D as Specfem2D,
} from "../../schema";

// What free edges are warned with.
const FREE_EDGES = "The waves reflect off the domain's sides and bottom and come back into the records.";

export function SpecfemSettings({
  settings,
  qualityFactor,
  machine,
  costWarning,
  refusals,
  onChange,
}: {
  settings: Specfem2D;
  /** The line's, the ground's: null, an elastic line. */
  qualityFactor: number | null;
  machine: Machine | null;
  /** The caution of a line long to run (lineCostWarning). */
  costWarning?: string;
  refusals: Refusal[];
  onChange(next: Specfem2D): void;
}) {
  const set = (changes: Partial<Specfem2D>) => onChange({ ...settings, ...changes });
  const refused = (field: keyof Specfem2D) => refusedAt(refusals, ["line", "specfem2d", field])[0];
  const axisymmetric = settings.geometry === "axisymmetric";
  const pml = settings.absorbing_boundary === "c-pml";
  const warnings = cpuWarnings(settings, machine);
  return (
    <>
      <Group title="The mesh">
        <SegmentedField<Specfem2D["geometry"]>
          label="Each shot meshed"
          title={
            "The shot's section run whole (a line source), or the ground spun round the shot (a point source, for a ground the same all along)\nA GPU runs only plane strain, without C-PML."
          }
          warning={warnings.geometry}
          value={settings.geometry}
          options={[
            { value: "axisymmetric", label: "Around it (axisymmetric)" },
            { value: "plane_strain", label: "As a section (plane strain)" },
          ]}
          onChange={(geometry) => onChange(withGeometry(settings, geometry))}
        />
        <SegmentedField<Specfem2D["meshing"]>
          label="Its elements"
          title={
            "Free-form follows any boundary: a drawn body, a circle\nIn rows (plane strain only: straight columns, rows along the boundaries), each boundary must run across the ground, one under the other; most often several times cheaper to run\nChecking the meshes tells the line's time either way."
          }
          warning={costWarning}
          value={settings.meshing}
          options={[
            { value: "free", label: "Free-form" },
            { value: "rows", label: "In rows", disabled: axisymmetric },
          ]}
          onChange={(meshing) => set({ meshing })}
        />
        {axisymmetric && (
          <p className="note">An axisymmetric run is meshed free-form: in rows, its C-PML grows beside the axis.</p>
        )}
        <NumberField
          label="Points a wavelength"
          gt={0}
          takenOnLeave
          title="GLL points for each S wavelength at the wavelet's top frequency: the elements' size"
          value={settings.points_per_wavelength}
          error={refused("points_per_wavelength")}
          onChange={(points) => set({ points_per_wavelength: points })}
        />
        <NumberField
          label="Time step"
          unit="s"
          optional="the mesh's"
          gt={0}
          step={0.0001}
          takenOnLeave
          title="The mesh's stable one, or this, cut to a whole fraction of the record's sample interval"
          value={settings.time_step_s ?? Number.NaN}
          error={refused("time_step_s")}
          onChange={(timeStepS) => set({ time_step_s: bound(timeStepS) })}
        />
      </Group>

      <Group title="The domain's edges" note="Its sides and its bottom; its top is the free surface.">
        <SegmentedField<Specfem2D["absorbing_boundary"]>
          label="Absorbed by"
          title={
            "C-PML layers, Stacey's condition (plane strain only), or nothing: free edges, off which the waves reflect\nA GPU runs only Stacey's edges or free ones."
          }
          warning={settings.absorbing_boundary === "none" ? FREE_EDGES : warnings.absorbing_boundary}
          value={settings.absorbing_boundary}
          options={[
            { value: "c-pml", label: "C-PML" },
            { value: "stacey", label: "Stacey", disabled: axisymmetric },
            { value: "none", label: "Free" },
          ]}
          onChange={(absorbing_boundary) => set({ absorbing_boundary })}
        />
        {axisymmetric && <p className="note">SPECFEM2D has no Stacey conditions in an axisymmetric run.</p>}
        <NumberField
          label="Thickness"
          unit="elements"
          whole
          min={1}
          takenOnLeave
          title={pml ? "The absorbing layers, in the coarsest elements" : "A margin of plain elements, the coarsest"}
          value={settings.pml_element_count}
          error={refused("pml_element_count")}
          onChange={(elements) => set({ pml_element_count: elements })}
        />
        {pml && (
          <>
            <NumberField
              label="Stretch"
              min={1}
              takenOnLeave
              title="The layers' stretch at their outer edge (K_MAX_PML); 1 for none"
              value={settings.max_pml_stretching}
              error={refused("max_pml_stretching")}
              onChange={(stretching) => set({ max_pml_stretching: stretching })}
            />
            <NumberField
              label="Damping"
              optional="auto"
              gt={0}
              takenOnLeave
              title="SPECFEM2D's damping of the layers divided by this; auto: the ground's fastest P over its slowest S, 2 at least"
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
              optional="the line's Q"
              gt={0}
              takenOnLeave
              title="The bulk's quality factor; Qμ is the line's Q, the ground's"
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
              title="N_SLS"
              value={settings.standard_linear_solid_count}
              error={refused("standard_linear_solid_count")}
              onChange={(count) => set({ standard_linear_solid_count: count })}
            />
          </>
        ) : (
          <p className="note">
            Elastic: no Q in the runs, nor in the line's truth. Give the ground's Q to attenuate them.
          </p>
        )}
      </Group>

      <Group title="Source mechanism">
        <SegmentedField<Specfem2D["source_type"]>
                title="What the shot is: a vertical or horizontal force at the surface, or an explosion (a pressure source)"
          label="At the shot"
          value={settings.source_type}
          options={[
            { value: "vertical", label: "Vertical force" },
            { value: "horizontal", label: "Horizontal force", disabled: axisymmetric },
            { value: "explosion", label: "Explosion", disabled: axisymmetric },
          ]}
          onChange={(source_type) => set({ source_type })}
        />
        {axisymmetric && (
          <p className="note">
            An axisymmetric run takes a vertical force: a horizontal one is not the same all round the axis, and
            SPECFEM2D runs no explosion there.
          </p>
        )}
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
  const refusedEntries = refusedAt(refusals, ["line", "specfem2d"]).filter((reason) => reason.startsWith(REFUSED_ENTRY));
  return (
    <Group title="Other Par_file entries" note="Any other entry of SPECFEM2D's Par_file, written as given.">
      {entries.length > 0 && (
        <ol className="par-file">
          {entries.map(([name, value], i) => (
            <li key={i}>
              <TextField title="A parameter of SPECFEM2D's Par_file, by its name there" label="Name" value={name} onChange={(next) => edited(i, [next, value])} />
              <TextField title="The parameter's value, as the Par_file writes it" label="Value" value={parText(value)} onChange={(next) => edited(i, [name, parValue(next)])} />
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
