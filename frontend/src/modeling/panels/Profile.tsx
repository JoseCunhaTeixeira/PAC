// The profile on the drawn ground: where its receivers and shots stand (x along the profile, on the
// surface), its records, source and noise, and its file (JSON, which YAML reads) for every other
// setting.

import { messageOf, type Place, type Refusal } from "../../api";
import { useState } from "react";
import { CrossIcon } from "../../kit/icons";
import { Failed, NumberField, NumberInput, Refusals, SegmentedField, Toggle } from "../../kit/kit";
import { bound } from "../../kit/numbers";
import { useTouchScreen } from "../../kit/media";
import { samplingCaution } from "../cautions";
import { receiverSpacingM } from "../../components/records";
import { isWithin, refusedAt } from "../api";
import {
  editProfile,
  editShotRule,
  moveReceiver,
  moveShot,
  placeRow,
  removeReceiver,
  removeShot,
  shotsByHand,
  shotsByRule,
} from "../edit";
import { receiverPositionsM } from "../model";
import type { Selection } from "../Section";
import { Group } from "./Group";
import { SourceGroup } from "./Source";
import type {
  SchemaDrawingAndProfile as DrawingAndProfile,
  SchemaProfileDescription as ProfileFile,
  SchemaMotionQuantity as MotionQuantity,
  SchemaPreview as Preview,
} from "../../schema";

interface Props {
  /** The drawing's name. */
  name: string;
  drawing: DrawingAndProfile;
  preview: Preview | null;
  selection: Selection;
  /** What the server refused, each reason at its place (drawingRefusalsOf). */
  refusals: Refusal[];
  onSelect(selection: Selection): void;
  onEdit(next: DrawingAndProfile): void;
}

export function ProfilePanel({ name, drawing, preview, selection, refusals, onSelect, onEdit }: Props) {
  const touch = useTouchScreen();
  const profile = drawing.profile;
  const set = (changes: Partial<ProfileFile>) => onEdit(editProfile(drawing, changes));
  const receiverXsM = receiverPositionsM(profile.receivers);
  const shotXsM = profile.shots.positions_m ?? preview?.shot_positions_m ?? [];
  const byHand = profile.shots.positions_m != null;
  // The row's fields, set apart from the receivers until placed; they follow the receivers as
  // placed (placed one at a time, their count and their usual spacing once a row's two are),
  // empty while none is.
  const placed = {
    firstM: receiverXsM[0] ?? drawing.drawing.span_m[0],
    spacingM: profile.receivers?.spacing_m ?? receiverSpacingM(receiverXsM) ?? Number.NaN,
    count: receiverXsM.length >= 2 ? receiverXsM.length : Number.NaN,
  };
  const [row, setRow] = useState(placed);
  const [rowOf, setRowOf] = useState(profile.receivers);
  if (rowOf !== profile.receivers) {
    setRowOf(profile.receivers);
    setRow(placed);
  }
  const rowGiven = Number.isFinite(row.firstM) && row.spacingM > 0 && Number.isInteger(row.count) && row.count >= 2;
  // What the server refuses with no field of the panel to say it (the profile's own, its receivers'),
  // atop it.
  const atop = refusedAt(
    refusals.filter((refusal) => !saidOnAField(profile, refusal)),
    ["profile"],
  );

  return (
    <div className="inspector">
      <Refusals reasons={atop} />
      <Group title={`Receivers, ${receiverXsM.length}`} note={touch ? "Place a row, or tap with the receiver tool." : "Place a row, or click with the receiver tool."}>
        {receiverXsM.length === 0 && <p className="note">No receivers yet.</p>}
        <NumberField
          title="Position of the first receiver"
          label="First at x"
          unit="m"
          value={row.firstM}
          onChange={(firstM) => setRow({ ...row, firstM })}
        />
        <NumberField
          title="Distance between two receivers"
          label="Spacing"
          unit="m"
          gt={0}
          step={0.5}
          optional="—"
          value={row.spacingM}
          onChange={(spacingM) => setRow({ ...row, spacingM })}
        />
        <NumberField
          title="Number of receivers in the row"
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
          data-tip={rowGiven ? undefined : "Fill in first x, spacing and count"}
          onClick={() => onEdit(placeRow(drawing, row.firstM, row.spacingM, row.count))}
        >
          Place the row
        </button>
        {receiverXsM.length > 0 && (
          <Places
            what="Receiver"
            xsM={receiverXsM}
            chosen={selection?.kind === "receiver" ? selection.index : -1}
            onSelect={(index) => onSelect({ kind: "receiver", index })}
            onMove={(index, xM) => onEdit(moveReceiver(drawing, index, xM))}
            onRemove={(index) => {
              onSelect(null);
              onEdit(removeReceiver(drawing, index));
            }}
          />
        )}
      </Group>

      <Group title={`Shots, ${shotXsM.length}`} note="Use the shot tool, or a rule from the receivers.">
        <SegmentedField<"hand" | "rule">
          title="By hand, or by a rule"
          label="Placed"
          value={byHand ? "hand" : "rule"}
          options={[
            { value: "hand", label: "By hand" },
            { value: "rule", label: "By rule" },
          ]}
          onChange={(how) => {
            onSelect(null);
            onEdit(how === "hand" ? shotsByHand(drawing, shotXsM) : shotsByRule(drawing));
          }}
        />
        {byHand ? (
          <>
            {shotXsM.length === 0 && <p className="note">{touch ? "No shots. Tap with the shot tool to place one." : "No shots. Click with the shot tool to place one."}</p>}
            {shotXsM.length > 0 && (
              <Places
                what="Shot"
                xsM={shotXsM}
                chosen={selection?.kind === "shot" ? selection.index : -1}
                onSelect={(index) => onSelect({ kind: "shot", index })}
                onMove={(index, xM) => onEdit(moveShot(drawing, index, xM, shotXsM))}
                onRemove={(index) => {
                  onSelect(null);
                  onEdit(removeShot(drawing, index, shotXsM));
                }}
              />
            )}
          </>
        ) : (
          <>
            <NumberField
              title="Inner shots, one every N receivers"
              label="A shot every"
              unit="receivers"
              whole
              min={1}
              optional="none"
              takenOnLeave
              value={profile.shots.every ?? Number.NaN}
              error={refusedAt(refusals, ["profile", "shots", "every"])[0]}
              onChange={(every) => onEdit(editShotRule(drawing, { every: bound(every) }))}
            />
            <NumberField
              title="End shots' distance beyond the receivers"
              label="End shots"
              unit="spacings out"
              whole
              min={1}
              optional="1 to 10"
              takenOnLeave
              value={profile.shots.end_spacing_count ?? Number.NaN}
              error={refusedAt(refusals, ["profile", "shots", "end_spacing_count"])[0]}
              onChange={(count) => onEdit(editShotRule(drawing, { end_spacing_count: bound(count) }))}
            />
            <Toggle
              label="Between receivers"
              title="Shots half-way between receivers"
              checked={profile.shots.between}
              onChange={(between) => onEdit(editShotRule(drawing, { between }))}
            />
            <p className="note">Dragging one shot places all of them by hand.</p>
          </>
        )}
      </Group>

      <Group title="Records">
        {/* A sample at least, as sigpipe's check: each bounded by the other. */}
        <NumberField
          title="Duration of each record"
          label="Length"
          unit="s"
          min={1 / profile.record.sampling_frequency_hz}
          step={0.1}
          takenOnLeave
          value={profile.record.duration_s}
          onChange={(durationS) => set({ record: { ...profile.record, duration_s: durationS } })}
        />
        <NumberField
          title="Samples per second"
          label="Sampled at"
          unit="Hz"
          min={1 / profile.record.duration_s}
          step={100}
          takenOnLeave
          value={profile.record.sampling_frequency_hz}
          warning={samplingCaution(profile.record.sampling_frequency_hz)}
          onChange={(samplingFrequencyHz) => set({ record: { ...profile.record, sampling_frequency_hz: samplingFrequencyHz } })}
        />
        <SegmentedField<MotionQuantity> title="What the receivers record (vertical)"
          label="The receivers record"
          value={profile.record.quantity}
          options={[
            { value: "displacement", label: "Displacement" },
            { value: "velocity", label: "Velocity" },
            { value: "acceleration", label: "Acceleration" },
          ]}
          onChange={(quantity) => set({ record: { ...profile.record, quantity } })}
        />
      </Group>

      <SourceGroup
        drawing={name}
        source={profile.source}
        samplingFrequencyHz={profile.record.sampling_frequency_hz}
        refusals={refusals}
        onChange={(source) => set({ source })}
      />

      <Group title="Noise">
        <Toggle
          label="Clean records"
          title="As SPECFEM2D models them, nothing added"
          checked={profile.noise.clean}
          onChange={(clean) => set({ noise: { ...profile.noise, clean } })}
        />
        <NumberField
          label="Signal to noise"
          unit="dB"
          optional="no white noise"
          takenOnLeave
          title="White noise level below the records"
          disabled={profile.noise.clean}
          value={profile.noise.snr_db ?? Number.NaN}
          onChange={(snrDb) => set({ noise: { ...profile.noise, snr_db: bound(snrDb) } })}
        />
        <NumberField
          title="Noise bursts in each record"
          label="Bursts"
          whole
          min={0}
          takenOnLeave
          disabled={profile.noise.clean}
          value={profile.noise.burst_count}
          onChange={(burstCount) => set({ noise: { ...profile.noise, burst_count: burstCount } })}
        />
        <NumberField
          title="Spikes in each record"
          label="Spikes"
          whole
          min={0}
          takenOnLeave
          disabled={profile.noise.clean}
          value={profile.noise.spike_count}
          onChange={(spikeCount) => set({ noise: { ...profile.noise, spike_count: spikeCount } })}
        />
        <NumberField
          label="Seed"
          whole
          min={0}
          takenOnLeave
          title="Same seed, same noise and end shots"
          value={profile.seed}
          onChange={(seed) => set({ seed })}
        />
      </Group>

      <ProfileFileText profile={profile} onChange={(next) => onEdit({ ...drawing, profile: next })} />
    </div>
  );
}

/** Whether a field of the panel says `refusal` (each what is within its place): its shots' rule's,
 * where a rule places them; its source's (SourceGroup says all of its own). */
function saidOnAField(profile: ProfileFile, refusal: Refusal): boolean {
  const rule: Place[] = [
    ["profile", "shots", "every"],
    ["profile", "shots", "end_spacing_count"],
  ];
  const places: Place[] = [...(profile.shots.positions_m == null ? rule : []), ["profile", "source"]];
  return places.some((place) => isWithin(refusal, place));
}

/** Where each receiver or shot (`what`) stands: its x along the profile (m), each edited. Folded
 * until opened by hand or by one of them chosen (on the section, or by its field); only a hand
 * folds it again, never a removal. */
function Places(props: {
  what: "Receiver" | "Shot";
  xsM: number[];
  chosen: number;
  onSelect(index: number): void;
  onMove(index: number, xM: number): void;
  onRemove(index: number): void;
}) {
  const { what, xsM, chosen } = props;
  const [open, setOpen] = useState(chosen >= 0);
  const [chosenBefore, setChosenBefore] = useState(chosen);
  if (chosen !== chosenBefore) {
    setChosenBefore(chosen);
    if (chosen >= 0) setOpen(true);
  }
  return (
    <details className="fold positions" open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>Positions</summary>
      <div className="places">
        <table className="points">
          <thead>
            <tr>
              <th />
              <th scope="col">x (m)</th>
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
                    title="Horizontal position"
                    unit="m"
                    takenOnLeave
                    value={Number(xM.toFixed(6))}
                    onChange={(value) => props.onMove(i, value)}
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
    </details>
  );
}

/** The profile's file, every setting, as JSON (which YAML reads): edited and applied whole, its
 * ground the drawing's. */
function ProfileFileText({ profile, onChange }: { profile: ProfileFile; onChange(next: ProfileFile): void }) {
  const written = JSON.stringify(profile, null, 2);
  // The text typed and the profile it was typed on: set aside once the profile changes elsewhere.
  const [draft, setDraft] = useState<{ text: string; of: ProfileFile } | null>(null);
  const text = draft !== null && draft.of === profile ? draft.text : written;
  const [error, setError] = useState<string | null>(null);
  const apply = () => {
    try {
      const read = JSON.parse(text) as ProfileFile;
      if (typeof read !== "object" || read === null || Array.isArray(read))
        throw new Error("The profile file must be a JSON object of settings.");
      setError(null);
      setDraft(null);
      onChange({ ...read, ground: profile.ground });
    } catch (failure) {
      setError(messageOf(failure));
    }
  };
  return (
    <details className="fold profile-file">
      <summary>The profile file, every setting</summary>
      <p className="note">This JSON sets the profile. The ground comes from the drawing.</p>
      <textarea
        aria-label="The profile file"
        value={text}
        spellCheck={false}
        rows={18}
        onChange={(event) => setDraft({ text: event.target.value, of: profile })}
      />
      {error && <Failed title="The profile file was not applied">{error}</Failed>}
      <button type="button" className="secondary" onClick={apply}>
        Apply the file
      </button>
    </details>
  );
}
