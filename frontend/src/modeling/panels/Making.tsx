// Making the line: SPECFEM2D (what sigpipe finds, its settings) and the checks of the grid and of
// a shot's meshes, which the run bar's Check runs. The line is made by PAC's job, from the run
// bar.

import { AlertIcon, CheckIcon, CpuIcon } from "../../kit/icons";
import { Card, Failed, Fields, SelectField } from "../../kit/kit";
import { num } from "../../kit/numbers";
import { editLine, lineCostWarning } from "../edit";
import type { Refusal } from "../../api";
import { SpecfemSettings } from "./Specfem";
import type {
  SchemaCheck as Check,
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaMachine as Machine,
  SchemaPreview as Preview,
} from "../../schema";

interface Props {
  drawing: DrawingAndLine;
  preview: Preview | null;
  machine: Machine | null;
  checks: Check[] | null;
  /** Why the drawing could not be checked (null: nothing failed). */
  checkFailure: string | null;
  /** Why its making could not be timed (null: nothing failed). */
  timingFailure: string | null;
  /** What the server refused of SPECFEM2D's settings, each reason at its place (drawingRefusalsOf). */
  refusals: Refusal[];
  onEdit(next: DrawingAndLine, step?: "new" | "same"): void;
}

export function MakingPanel({
  drawing,
  preview,
  machine,
  checks,
  checkFailure,
  timingFailure,
  refusals,
  onEdit,
}: Props) {
  const line = drawing.line;
  const shotXsM = preview?.shot_positions_m ?? [];
  return (
    <div className="inspector">
      <Card title="Programs" icon={<CpuIcon size={17} />} hint="The SPECFEM2D that makes the shots">
        {machine && <p className="note">{machine.specfem2d_check}</p>}
      </Card>
      <SpecfemSettings
        settings={line.specfem2d}
        qualityFactor={line.quality_factor}
        samplingFrequencyHz={line.record.sampling_frequency_hz}
        machine={machine}
        costWarning={lineCostWarning(checks)}
        refusals={refusals}
        onChange={(specfem2d) => onEdit(editLine(drawing, { specfem2d }))}
      />

      <Card title="Checks" hint="The grid and a shot's meshes">
        {shotXsM.length > 0 && (
          <Fields min={140}>
            <SelectField
              label="Meshes of shot"
              value={String(drawing.shot)}
              onChange={(shot) => onEdit({ ...drawing, shot: Number(shot) }, "same")}
            >
              {shotXsM.map((xM, i) => (
                <option key={i} value={i}>
                  {i + 1}, at x {num(xM, 4)} m
                </option>
              ))}
            </SelectField>
          </Fields>
        )}
        {checks === null && checkFailure === null && <p className="note">Check, beside Make the line, runs them.</p>}
        {checkFailure !== null && <Failed title="The drawing could not be checked">{checkFailure}</Failed>}
        {checks && (
          <ul className="checks">
            {checks.map((check) => (
              <li key={check.name} className={check.holds ? "holds" : "fails"}>
                <span className="check-mark" aria-hidden="true">
                  {check.holds ? <CheckIcon size={15} /> : <AlertIcon size={15} />}
                </span>
                <div>
                  <strong>{check.name}</strong>
                  <span>{check.found}</span>
                </div>
              </li>
            ))}
          </ul>
        )}
        {timingFailure && <Failed title="The making could not be timed">{timingFailure}</Failed>}
      </Card>
    </div>
  );
}
