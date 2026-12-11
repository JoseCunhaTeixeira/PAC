// The line on the drawn ground: where its receivers and shots stand (x along the line, depth
// below the surface), its records, source and noise, and its file (JSON, which YAML reads) for
// every other setting.

import { messageOf } from "../../api";
import { useState } from "react";
import { CrossIcon } from "../../kit/icons";
import { Failed, FieldError, NumberField, NumberInput, SegmentedField, Toggle } from "../../kit/kit";
import { bound } from "../../kit/numbers";
import { receiverSpacingM } from "../../components/records";
import { refusedAt, type Refusal, within } from "../api";
import {
  editLine,
  editShotRule,
  moveReceiver,
  moveShot,
  placeRow,
  removeReceiver,
  removeShot,
  shotsByHand,
  shotsByRule,
} from "../edit";
import { receiverDepthsM, receiverPositionsM, shotDepthsM } from "../model";
import type { Selection } from "../Section";
import { Group } from "./Group";
import { SourceGroup } from "./Source";
import type {
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaLineDescription as LineFile,
  SchemaMotionQuantity as MotionQuantity,
  SchemaPreview as Preview,
} from "../../schema";

interface Props {
  /** The drawing's name. */
  name: string;
  drawing: DrawingAndLine;
  preview: Preview | null;
  selection: Selection;
  /** What the server refused, each reason at its place (api.refusalsOf). */
  refusals: Refusal[];
  onSelect(selection: Selection): void;
  onEdit(next: DrawingAndLine): void;
}

export function LinePanel({ name, drawing, preview, selection, refusals, onSelect, onEdit }: Props) {
  const line = drawing.line;
  const set = (changes: Partial<LineFile>) => onEdit(editLine(drawing, changes));
  const receiverXsM = receiverPositionsM(line.receivers);
  const receiverZsM = receiverDepthsM(line.receivers);
  const shotXsM = line.shots.positions_m ?? preview?.shot_positions_m ?? [];
  const shotZsM = shotDepthsM(line.shots, shotXsM);
  const byHand = line.shots.positions_m != null;
  // The row's fields, set apart from the receivers until placed; they follow the receivers as
  // placed (placed one at a time, their count and their usual spacing), empty while none is.
  const placed = {
    firstM: receiverXsM[0] ?? drawing.drawing.span_m[0],
    spacingM: line.receivers?.spacing_m ?? receiverSpacingM(receiverXsM) ?? Number.NaN,
    count: receiverXsM.length || Number.NaN,
  };
  const [row, setRow] = useState(placed);
  const [rowOf, setRowOf] = useState(line.receivers);
  if (rowOf !== line.receivers) {
    setRowOf(line.receivers);
    setRow(placed);
  }
  const rowGiven = Number.isFinite(row.firstM) && row.spacingM > 0 && Number.isInteger(row.count) && row.count >= 2;

  return (
    <div className="inspector">
      <Group
        title={`Receivers, ${receiverXsM.length}`}
        note="Place a row here, or one at a time with the receiver tool: dragged down, it stands underground."
      >
        {receiverXsM.length === 0 && <p className="note">No receivers: place a row, or click with the receiver tool.</p>}
        <NumberField
          title="Where the first receiver is along the line"
          label="First at x"
          unit="m"
          value={row.firstM}
          onChange={(firstM) => setRow({ ...row, firstM })}
        />
        <NumberField
          title="The distance from one receiver to the next"
          label="Spacing"
          unit="m"
          gt={0}
          step={0.5}
          optional="—"
          value={row.spacingM}
          onChange={(spacingM) => setRow({ ...row, spacingM })}
        />
        <NumberField
          title="How many receivers the row holds"
          label="Count"
          whole
          min={2}
          optional="—"
          value={row.count}
          onChange={(count) => setRow({ ...row, count })}
        />
        <button
          type="button"
          className="secondary"
          disabled={!rowGiven}
          data-tip={rowGiven ? undefined : "Give the row's first x, its spacing and its count (two at least)"}
          onClick={() => onEdit(placeRow(drawing, row.firstM, row.spacingM, row.count))}
        >
          Place the row
        </button>
        {receiverXsM.length > 0 && (
          <Places
            what="Receiver"
            xsM={receiverXsM}
            depthsM={receiverZsM}
            chosen={selection?.kind === "receiver" ? selection.index : -1}
            refusals={within(refusals, ["line", "receivers", "depths_m"])}
            onSelect={(index) => onSelect({ kind: "receiver", index })}
            onMove={(index, xM, depthM) => onEdit(moveReceiver(drawing, index, xM, depthM))}
            onRemove={(index) => {
              onSelect(null);
              onEdit(removeReceiver(drawing, index));
            }}
          />
        )}
      </Group>

      <Group title={`Shots, ${shotXsM.length}`} note="By hand, each where the shot tool places it; by rule, the line places them from its receivers.">
        <SegmentedField<"hand" | "rule">
          title="Each shot where it is placed, or placed by the line's rule"
          label="Placed"
          value={byHand ? "hand" : "rule"}
          options={[
            { value: "hand", label: "By hand" },
            { value: "rule", label: "By rule" },
          ]}
          onChange={(how) => {
            onSelect(null);
            onEdit(how === "hand" ? shotsByHand(drawing, shotXsM, shotZsM) : shotsByRule(drawing));
          }}
        />
        {byHand ? (
          <>
            {shotXsM.length === 0 && <p className="note">No shots: click with the shot tool to place one.</p>}
            {shotZsM.some((depthM) => depthM > 0) && (
              <p className="note">Placed by hand to stand underground: a rule's shots stand on the surface.</p>
            )}
            {shotXsM.length > 0 && (
              <Places
                what="Shot"
                xsM={shotXsM}
                depthsM={shotZsM}
                chosen={selection?.kind === "shot" ? selection.index : -1}
                refusals={within(refusals, ["line", "shots", "depths_m"])}
                onSelect={(index) => onSelect({ kind: "shot", index })}
                onMove={(index, xM, depthM) => onEdit(moveShot(drawing, index, xM, depthM, shotXsM, shotZsM))}
                onRemove={(index) => {
                  onSelect(null);
                  onEdit(removeShot(drawing, index, shotXsM, shotZsM));
                }}
              />
            )}
          </>
        ) : (
          <>
            <NumberField
              title="A shot at every so many receivers inside the line, from its first. Empty: only the two end shots."
              label="A shot every"
              unit="receivers"
              whole
              min={1}
              optional="none"
              takenOnLeave
              value={line.shots.every ?? Number.NaN}
              error={refusedAt(refusals, ["line", "shots", "every"])[0]}
              onChange={(every) => onEdit(editShotRule(drawing, { every: bound(every) }))}
            />
            <NumberField
              title="How far past each end of the line its end shots stand, in receiver spacings (between receivers, half a spacing less). Empty: drawn 1 to 10 for each end from the seed."
              label="End shots"
              unit="spacings out"
              whole
              min={1}
              optional="1 to 10"
              takenOnLeave
              value={line.shots.end_spacing_count ?? Number.NaN}
              error={refusedAt(refusals, ["line", "shots", "end_spacing_count"])[0]}
              onChange={(count) => onEdit(editShotRule(drawing, { end_spacing_count: bound(count) }))}
            />
            <Toggle
              label="Between receivers"
              title="Each shot half-way between two receivers, or at one"
              checked={line.shots.between}
              onChange={(between) => onEdit(editShotRule(drawing, { between }))}
            />
            <p className="note">A rule's shots stand on the surface: one dragged down places them all by hand.</p>
          </>
        )}
      </Group>

      <Group title="Records">
        <NumberField
          title="How long each record lasts"
          label="Length"
          unit="s"
          gt={0}
          step={0.1}
          takenOnLeave
          value={line.record.duration_s}
          onChange={(durationS) => set({ record: { ...line.record, duration_s: durationS } })}
        />
        <NumberField
          title="How many samples each record holds per second"
          label="Sampled at"
          unit="Hz"
          gt={0}
          step={100}
          takenOnLeave
          value={line.record.sampling_frequency_hz}
          onChange={(samplingFrequencyHz) => set({ record: { ...line.record, sampling_frequency_hz: samplingFrequencyHz } })}
        />
        <SegmentedField<MotionQuantity> title="What the receivers record of the ground's vertical motion"
          label="The receivers record"
          value={line.record.quantity}
          options={[
            { value: "displacement", label: "Displacement" },
            { value: "velocity", label: "Velocity" },
            { value: "acceleration", label: "Acceleration" },
          ]}
          onChange={(quantity) => set({ record: { ...line.record, quantity } })}
        />
      </Group>

      <SourceGroup drawing={name} source={line.source} refusals={refusals} onChange={(source) => set({ source })} />

      <Group title="Noise">
        <Toggle
          label="Clean records, nothing added"
          title="The records as SPECFEM2D makes them: no noise, no bad trace, no trigger error"
          checked={line.noise.clean}
          onChange={(clean) => set({ noise: { ...line.noise, clean } })}
        />
        <NumberField
          label="Signal to noise"
          unit="dB"
          optional="no white noise"
          takenOnLeave
          title="How far under the records' level the white noise stands. Empty: no white noise."
          disabled={line.noise.clean}
          value={line.noise.snr_db ?? Number.NaN}
          onChange={(snrDb) => set({ noise: { ...line.noise, snr_db: bound(snrDb) } })}
        />
        <NumberField
          title="In each record, bursts of noise (3 levels, 32 samples), each on 2 to 5 neighbouring traces"
          label="Bursts"
          whole
          min={0}
          takenOnLeave
          disabled={line.noise.clean}
          value={line.noise.burst_count}
          onChange={(burstCount) => set({ noise: { ...line.noise, burst_count: burstCount } })}
        />
        <NumberField
          title="In each record, spikes (10 levels, one sample), each on 2 to 5 neighbouring traces"
          label="Spikes"
          whole
          min={0}
          takenOnLeave
          disabled={line.noise.clean}
          value={line.noise.spike_count}
          onChange={(spikeCount) => set({ noise: { ...line.noise, spike_count: spikeCount } })}
        />
        <NumberField
          label="Seed"
          whole
          min={0}
          takenOnLeave
          title="What the noise and a rule's end shots are drawn from: the same seed, the same line"
          value={line.seed}
          onChange={(seed) => set({ seed })}
        />
      </Group>

      <LineFileText line={line} onChange={(next) => onEdit({ ...drawing, line: next })} />
    </div>
  );
}

/** Where each receiver or shot (`what`) stands: its x along the line and its depth below the
 * surface (m), each edited; the depths' refusals (`refusals`) under the table, by row. */
function Places(props: {
  what: "Receiver" | "Shot";
  xsM: number[];
  depthsM: number[];
  chosen: number;
  refusals: Refusal[];
  onSelect(index: number): void;
  onMove(index: number, xM: number, depthM: number): void;
  onRemove(index: number): void;
}) {
  const { what, xsM, depthsM, chosen, refusals } = props;
  return (
    <details className="fold positions" open={chosen >= 0}>
      <summary>Where each one stands</summary>
      <div className="places">
        <table className="points">
          <thead>
            <tr>
              <th />
              <th scope="col">x (m)</th>
              <th scope="col">Depth (m)</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {xsM.map((xM, i) => (
              <tr key={i} className={i === chosen ? "chosen" : undefined} onFocus={() => props.onSelect(i)}>
                <th scope="row">{i + 1}</th>
                <td>
                  <NumberInput
                    aria-label={`${what} ${i + 1}: x`}
                    title="Along the line"
                    unit="m"
                    takenOnLeave
                    value={Number(xM.toFixed(6))}
                    onChange={(value) => props.onMove(i, value, depthsM[i])}
                  />
                </td>
                <td>
                  <NumberInput
                    aria-label={`${what} ${i + 1}: depth`}
                    title="Below the surface where it stands"
                    unit="m"
                    min={0}
                    takenOnLeave
                    value={Number(depthsM[i].toFixed(6))}
                    onChange={(value) => props.onMove(i, xM, value)}
                  />
                </td>
                <td>
                  <button
                    type="button"
                    className="ghost icon"
                    aria-label={`Remove ${what.toLowerCase()} ${i + 1}`}
                    onClick={() => props.onRemove(i)}
                  >
                    <CrossIcon size={14} />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {xsM.map((_, i) =>
        refusedAt(refusals, [i]).map((reason) => (
          <FieldError key={`${i} ${reason}`}>
            {what} {i + 1}: {reason}
          </FieldError>
        )),
      )}
    </details>
  );
}

/** The line's file, every setting, as JSON (which YAML reads): edited and applied whole, its
 * ground the drawing's. */
function LineFileText({ line, onChange }: { line: LineFile; onChange(next: LineFile): void }) {
  const written = JSON.stringify(line, null, 2);
  // The text typed and the line it was typed on: set aside once the line changes elsewhere.
  const [draft, setDraft] = useState<{ text: string; of: LineFile } | null>(null);
  const text = draft !== null && draft.of === line ? draft.text : written;
  const [error, setError] = useState<string | null>(null);
  const apply = () => {
    try {
      const read = JSON.parse(text) as LineFile;
      if (typeof read !== "object" || read === null || Array.isArray(read))
        throw new Error("The line's file is a mapping of its settings.");
      setError(null);
      setDraft(null);
      onChange({ ...read, ground: line.ground });
    } catch (failure) {
      setError(messageOf(failure));
    }
  };
  return (
    <details className="fold line-file">
      <summary>The line's file, every setting</summary>
      <p className="note">As the line is made from it, in JSON; its ground is the drawing.</p>
      <textarea
        aria-label="The line's file"
        value={text}
        spellCheck={false}
        rows={18}
        onChange={(event) => setDraft({ text: event.target.value, of: line })}
      />
      {error && <Failed title="The line's file was not applied">{error}</Failed>}
      <button type="button" className="secondary" onClick={apply}>
        Apply the file
      </button>
    </details>
  );
}
