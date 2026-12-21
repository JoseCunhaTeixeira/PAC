// Making the line: SPECFEM2D (what sigpipe finds) and its settings. The line is made by PAC's job,
// from the run bar; the Checks tab checks it first.

import { CpuIcon } from "../../kit/icons";
import { Card } from "../../kit/kit";
import { editLine } from "../edit";
import type { Refusal } from "../../api";
import { SpecfemSettings } from "./Specfem";
import type { SchemaDrawingAndLine as DrawingAndLine, SchemaMachine as Machine } from "../../schema";

interface Props {
  drawing: DrawingAndLine;
  machine: Machine | null;
  /** What the server refused of SPECFEM2D's settings, each reason at its place (drawingRefusalsOf). */
  refusals: Refusal[];
  onEdit(next: DrawingAndLine, step?: "new" | "same"): void;
}

export function MakingPanel({ drawing, machine, refusals, onEdit }: Props) {
  const line = drawing.line;
  return (
    <div className="inspector">
      <Card title="Programs" icon={<CpuIcon size={17} />} hint="The SPECFEM2D that models the shots">
        {machine && <p className="note">{machine.specfem2d_check}</p>}
      </Card>
      <SpecfemSettings
        settings={line.specfem2d}
        qualityFactor={line.quality_factor}
        samplingFrequencyHz={line.record.sampling_frequency_hz}
        machine={machine}
        refusals={refusals}
        onChange={(specfem2d) => onEdit(editLine(drawing, { specfem2d }))}
      />
    </div>
  );
}
