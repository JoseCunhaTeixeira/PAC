// Making the line: SPECFEM2D (what sigpipe finds, its settings) and the checks of the grid and of
// a shot's meshes. The line is made by PAC's job, from the page's run bar.

import { AlertIcon, CheckIcon, CpuIcon } from "../../kit/icons";
import { Card, Fields, SelectField } from "../../kit/kit";
import { num } from "../../kit/numbers";
import { editLine, lineCostWarning } from "../edit";
import type { Refusal } from "../api";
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
  checking: boolean;
  /** What the server refused, each reason at its place (api.refusalsOf). */
  refusals: Refusal[];
  onEdit(next: DrawingAndLine): void;
  onCheck(): void;
}

export function MakingPanel({ drawing, preview, machine, checks, checking, refusals, onEdit, onCheck }: Props) {
  const line = drawing.line;
  const shotXsM = preview?.shot_positions_m ?? [];
  return (
    <div className="inspector">
      <Card title="Its programs" icon={<CpuIcon size={17} />} hint="SPECFEM2D's, which make each shot, as sigpipe finds them">
        {machine && <p className="note">{machine.specfem2d_check}</p>}
      </Card>
      <SpecfemSettings
        settings={line.specfem2d}
        qualityFactor={line.quality_factor}
        machine={machine}
        costWarning={lineCostWarning(checks)}
        refusals={refusals}
        onChange={(specfem2d) => onEdit(editLine(drawing, { specfem2d }))}
      />

      <Card title="Checks" hint="The grid, and a shot's meshes for SPECFEM2D.">
        {shotXsM.length > 0 && (
          <Fields min={140}>
            <SelectField
              label="Meshes of shot"
          title="The shot whose meshes are checked and shown"
              value={String(drawing.shot)}
              onChange={(shot) => onEdit({ ...drawing, shot: Number(shot) })}
            >
              {shotXsM.map((xM, i) => (
                <option key={i} value={i}>
                  {i + 1}, at x {num(xM, 4)} m
                </option>
              ))}
            </SelectField>
          </Fields>
        )}
        <button type="button" className="secondary" onClick={onCheck} disabled={checking}>
          {checking ? "Checking…" : "Check the grid and the meshes"}
        </button>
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
      </Card>
    </div>
  );
}
