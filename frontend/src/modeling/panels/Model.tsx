// The model, above the panel's tabs: where the drawn section stands along the line and how deep it
// goes below its top, each group of fields with its unit kept on one line; what the server refused
// of them under it. Its cells are sigpipe's, shown nowhere: the mesh follows the interfaces.

import { NumberInput } from "../../kit/kit";
import { type Refusal, within } from "../api";
import { editDrawing } from "../edit";
import { MODEL_FIELDS } from "../model";
import { Value } from "./Group";
import type { SchemaDrawingAndLine as DrawingAndLine } from "../../schema";

// The word each of the model's fields' refusals is said after.
const WORDS: Record<(typeof MODEL_FIELDS)[number], string> = { span_m: "Its span", depth_m: "Its depth" };

export function ModelFields({
  drawing,
  refusals,
  onEdit,
}: {
  drawing: DrawingAndLine;
  refusals: Refusal[];
  onEdit(next: DrawingAndLine): void;
}) {
  const { span_m: spanM, depth_m: depthM } = drawing.drawing;
  const set = (changes: Partial<DrawingAndLine["drawing"]>) => onEdit(editDrawing(drawing, changes));
  const refusedOf = (place: string) => within(refusals, ["drawing", place]);
  const invalid = (place: string) => (refusedOf(place).length ? "invalid" : undefined);
  const listed = MODEL_FIELDS.flatMap((place) => refusedOf(place).map((refusal) => `${WORDS[place]}: ${refusal.reason}`));
  return (
    <section className="model-row" aria-label="The model">
      <h3>Model</h3>
      <div className="model-values">
        <span className="model-group">
          <Value label="x">
            <NumberInput
              aria-label="The model from x"
              title="Where the model begins along the line"
              unit="m"
              lt={spanM[1]}
              takenOnLeave
              className={invalid("span_m")}
              value={spanM[0]}
              onChange={(value) => set({ span_m: [value, spanM[1]] })}
            />
          </Value>
          <Value label="to">
            <NumberInput
              aria-label="The model to x"
              title="Where the model ends along the line"
              unit="m"
              gt={spanM[0]}
              takenOnLeave
              className={invalid("span_m")}
              value={spanM[1]}
              onChange={(value) => set({ span_m: [spanM[0], value] })}
            />
          </Value>
          <span className="unit">m</span>
        </span>
        <span className="model-group">
          <Value label="depth">
            <NumberInput
              aria-label="The model's depth"
              title="How deep the model goes, below its top"
              unit="m"
              gt={0}
              takenOnLeave
              className={invalid("depth_m")}
              value={depthM}
              onChange={(value) => set({ depth_m: value })}
            />
          </Value>
          <span className="unit">m</span>
        </span>
      </div>
      {listed.length > 0 && (
        <ul className="part-refusals" role="alert">
          {listed.map((reason) => (
            <li key={reason}>{reason}</li>
          ))}
        </ul>
      )}
    </section>
  );
}
