// The ground: its layers, top first, each its values on its row, and between two layers their
// interface (its points folded; removing it merges the layer under it into the one over it); the
// half-space last, which nothing removes. Over them its shapes, the first on top, each hiding what
// it covers. Then the surface and the water table (where a soil is), and the quality factor.

import { Fragment, type ReactNode, useEffect, useRef, useState } from "react";
import { ArrowDownIcon, ArrowUpIcon, CrossIcon, ScissorsIcon, OutlineIcon } from "../../kit/icons";
import { Card, Empty, Failed, Fields, NumberField, NumberInput, TextInput, Toggle } from "../../kit/kit";
import { bound, type Bounds } from "../../kit/numbers";
import { COORDINATION_NUMBER_TIP } from "../../plots/PetroSectionCanvas";
import { refusedAt, type Refusal, rowWorded, within } from "../api";
import { shearVelocityColor } from "../colors";
import {
  editCurve,
  editLayer,
  editShape,
  moveShape,
  newMaterial,
  removeCurvePoint,
  removeInterface,
  removeOutlinePoint,
  removeShape,
  setCurve,
  splitLayer,
  withQualityFactor,
} from "../edit";
import { type CurveAt, type CurveName, hasSoil, type Point, soilName } from "../model";
import type { Selection, Tool } from "../Section";
import { Group, Value } from "./Group";
import type {
  SchemaAnyShape as Shape,
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaElastic as Elastic,
  SchemaMaterial as Material,
  SchemaPreview as Preview,
  SchemaSectionCurve as SectionCurve,
  SchemaSoil as Soil,
  SchemaSoilChoice as SoilChoice,
  SchemaSoilProperties as SoilProperties,
  SchemaSoilType as SoilType,
} from "../../schema";

// The Type field's choice for a soil of its own properties.
const OWN = "own";
// A soil's properties as the panel asks them: each its label, unit, meaning and bounds (sigpipe's).
const PROPERTIES: [keyof SoilProperties, string, string | undefined, string, Bounds][] = [
  ["sand_fraction", "Sand", undefined, "Its grains' share of sand; the silt is the rest", { min: 0, max: 1 }],
  ["clay_fraction", "Clay", undefined, "Its grains' share of clay", { min: 0, max: 1 }],
  ["porosity", "Porosity", undefined, "Its pores' share of its volume", { gt: 0, lt: 1 }],
  ["van_genuchten_alpha_per_m", "van Genuchten α", "1/m", "The inverse of its air-entry suction head", { gt: 0 }],
  ["van_genuchten_n", "van Genuchten n", undefined, "How spread its pores' sizes are", { gt: 1 }],
  ["residual_water_content", "Residual water", undefined, "The water its pores keep however dry, a share of its volume", { min: 0 }],
];

interface Props {
  drawing: DrawingAndLine;
  preview: Preview | null;
  selection: Selection;
  refusals: Refusal[];
  /** Each soil type's properties, the server's; null until they come. */
  soils: readonly SoilChoice[] | null;
  onSelect(selection: Selection): void;
  onEdit(next: DrawingAndLine): void;
  /** A tool taken up: the surface's and the water table's drawing begun. */
  onTool(tool: Tool): void;
}

export function GroundPanel({ drawing, preview, selection, refusals, soils, onSelect, onEdit, onTool }: Props) {
  const drawn = drawing.drawing;
  const picture = preview?.shear_velocity_picture;
  // A part's colour, as the section paints it: an elastic one's Vs, a soil's hatched.
  const swatch = (material: Material) =>
    material.kind === "elastic"
      ? shearVelocityColor(
          material.shear_velocity_m_per_s,
          picture?.min_shear_velocity_m_per_s ?? null,
          picture?.max_shear_velocity_m_per_s ?? null,
        )
      : null;
  const isChosen = (kind: "layer" | "interface" | "shape", index: number) =>
    selection !== null && selection.kind === kind && selection.index === index;
  const chosenPoint = (kind: "interface" | "shape", index: number) =>
    selection !== null && selection.kind === kind && selection.index === index ? selection.point : undefined;
  const last = drawn.layers.length - 1;
  return (
    <>
      <Card
        title="Layers"
        hint="Top first, the half-space last; between two layers, their interface. An interface drawn with its tool splits the layer it crosses."
        className="strata"
      >
        {drawn.background ? (
          <p className="note">
            Over the {drawn.background.kind} in <code>{drawn.background.path}</code>: its ground stands in for the layers,
            so no interface can be drawn on it. Shapes go over it.
          </p>
        ) : (
          <ol aria-label="Layers, the top one first">
            {drawn.layers.map((layer, i) => (
              <Fragment key={i}>
                {i > 0 && (
                  <InterfaceRow
                    index={i - 1}
                    curve={drawn.interfaces[i - 1]}
                    chosen={isChosen("interface", i - 1)}
                    point={chosenPoint("interface", i - 1)}
                    refusals={within(refusals, ["drawing", "interfaces", i - 1])}
                    onSelect={() => onSelect({ kind: "interface", index: i - 1 })}
                    onChange={(changes) => onEdit(editCurve(drawing, { kind: "interface", index: i - 1 }, changes))}
                    onRemovePoint={(point) => onEdit(removeCurvePoint(drawing, { kind: "interface", index: i - 1 }, point))}
                    onRemove={() => {
                      onSelect(null);
                      onEdit(removeInterface(drawing, i - 1));
                    }}
                  />
                )}
                <PartRow
                  what={i === last ? "half-space" : "layer"}
                  name={layer.name}
                  material={layer.material}
                  color={swatch(layer.material)}
                  chosen={isChosen("layer", i)}
                  refusals={within(refusals, ["drawing", "layers", i])}
                  soils={soils}
                  onSelect={() => onSelect({ kind: "layer", index: i })}
                  onChange={(changes) => onEdit(editLayer(drawing, i, changes))}
                  actions={
                    <button
                      type="button"
                      aria-label={`Split ${layer.name}`}
                      data-tip="Split it: a flat interface across it at its middle depth where it is thickest, both halves keeping its values"
                      onClick={() => {
                        onEdit(splitLayer(drawing, i));
                        onSelect({ kind: "layer", index: i + 1 });
                      }}
                    >
                      <ScissorsIcon size={14} />
                    </button>
                  }
                />
              </Fragment>
            ))}
          </ol>
        )}
      </Card>
      <Card title="Shapes" hint="Over the layers, the first on top: each hides what it covers." className="strata">
        {drawn.shapes.length ? (
          <ol aria-label="Shapes, the top one first">
            {drawn.shapes.map((shape, i) => (
              <PartRow
                key={i}
                what={shape.kind}
                name={shape.name}
                material={shape.material}
                color={swatch(shape.material)}
                chosen={isChosen("shape", i)}
                refusals={within(refusals, ["drawing", "shapes", i])}
                soils={soils}
                onSelect={() => onSelect({ kind: "shape", index: i })}
                onChange={(changes) => onEdit(editShape(drawing, i, changes))}
                actions={
                  <>
                    <button
                      type="button"
                      aria-label={`Move ${shape.name} up`}
                      data-tip="Up: over more shapes"
                      disabled={i === 0}
                      onClick={() => order(i, i - 1)}
                    >
                      <ArrowUpIcon size={14} />
                    </button>
                    <button
                      type="button"
                      aria-label={`Move ${shape.name} down`}
                      data-tip="Down: under more shapes"
                      disabled={i === drawn.shapes.length - 1}
                      onClick={() => order(i, i + 1)}
                    >
                      <ArrowDownIcon size={14} />
                    </button>
                    <button
                      type="button"
                      aria-label={`Remove ${shape.name}`}
                      data-tip="Remove the shape"
                      onClick={() => {
                        onSelect(null);
                        onEdit(removeShape(drawing, i));
                      }}
                    >
                      <CrossIcon size={14} />
                    </button>
                  </>
                }
              >
                <details className="part-geometry">
                  <summary>Where it is</summary>
                  <ShapeFields
                    shape={shape}
                    point={chosenPoint("shape", i)}
                    onChange={(changes) => onEdit(editShape(drawing, i, changes))}
                    onRemovePoint={(point) => onEdit(removeOutlinePoint(drawing, i, point))}
                  />
                </details>
              </PartRow>
            ))}
          </ol>
        ) : (
          <Empty icon={<OutlineIcon size={20} />} title="No shapes">
            Draw an outline, a circle, an ellipse or a rectangle with the tools on the left.
          </Empty>
        )}
      </Card>
      <CurveFields name="surface" drawing={drawing} selection={selection} refusals={refusals} onEdit={onEdit} onTool={onTool} />
      {(hasSoil(drawn) || drawn.water_table != null) && (
        <CurveFields
          name="water_table"
          drawing={drawing}
          selection={selection}
          refusals={refusals}
          onEdit={onEdit}
          onTool={onTool}
        />
      )}
      <Group
        title="Attenuation"
        note="The ground's quality factor, the shear one of every layer; empty: an elastic line, no attenuation."
      >
        <NumberField
          label="Q"
          optional="elastic"
          gt={0}
          takenOnLeave
          title="Made by SPECFEM2D's standard linear solids at 10 Hz. Empty: an elastic line, no Q in the runs nor in the line's truth."
          value={drawing.line.quality_factor ?? Number.NaN}
          error={refusedAt(refusals, ["line", "quality_factor"])[0]}
          onChange={(qualityFactor) => onEdit(withQualityFactor(drawing, bound(qualityFactor)))}
        />
      </Group>
    </>
  );

  function order(from: number, to: number) {
    onEdit(moveShape(drawing, from, to));
    onSelect({ kind: "shape", index: to });
  }
}

/** A layer's or a shape's row: its colour down its left, its name, what it is, its actions, then
 * its values (`children` under them); marked while chosen, and brought into view when chosen on
 * the section. A click or a focus within it chooses it. */
function PartRow(props: {
  what: string;
  name: string;
  material: Material;
  /** Its colour (null: a soil's, hatched). */
  color: string | null;
  chosen: boolean;
  /** The server's refusals of it, their places within it. */
  refusals: Refusal[];
  soils: readonly SoilChoice[] | null;
  onSelect(): void;
  onChange(changes: { name?: string; material?: Material }): void;
  actions: ReactNode;
  children?: ReactNode;
}) {
  const { what, name, material, color, chosen, refusals, onSelect, onChange } = props;
  const row = useRef<HTMLLIElement>(null);
  useEffect(() => {
    if (chosen) row.current?.scrollIntoView?.({ block: "nearest" });
  }, [chosen]);
  const setMaterial = (next: Material) => onChange({ material: next });
  const choose = useMaterialChoice(material, what === "layer" || what === "half-space" ? "layer" : "shape", setMaterial);
  const listed = [...new Set(refusals.map(rowWorded))];
  return (
    <li
      ref={row}
      className={chosen ? "part chosen" : "part"}
      onPointerDown={chosen ? undefined : onSelect}
      onFocus={chosen ? undefined : onSelect}
    >
      <i className={color === null ? "swatch soil" : "swatch"} style={color === null ? undefined : { background: color }} />
      <div className="part-body">
        <div className="part-head">
          <TextInput
            className="part-name"
            aria-label={`The ${what}'s name`}
            title={`The ${what}'s name, as the lists and the files say it`}
            value={name}
            onChange={(next) => onChange({ name: next })}
          />
          {what !== "layer" && <span className="part-kind">{what}</span>}
          <select
            className="part-material"
            aria-label="What it is made of"
            data-tip="What it is made of: an elastic material (its velocities and density) or a soil (its grains, converted by rock physics, which needs the water table)"
            value={material.kind}
            onChange={(event) => choose(event.target.value as Material["kind"])}
          >
            <option value="elastic">Elastic</option>
            <option value="soil">Soil</option>
          </select>
          <span className="row-actions">{props.actions}</span>
        </div>
        <MaterialValues material={material} refusals={refusals} soils={props.soils} onChange={setMaterial} />
        {props.children}
        {listed.length > 0 && (
          <ul className="part-refusals" role="alert">
            {listed.map((error) => (
              <li key={error}>{error}</li>
            ))}
          </ul>
        )}
      </div>
    </li>
  );
}

/** The class marking a value the server refused (at `place` within its part). */
const refusedClass = (refusals: Refusal[], place: string) => (within(refusals, [place]).length ? "invalid" : undefined);

/** How a part's row changes what its part is made of: to the material of that kind last given on
 * the row, back when chosen again, else a new one (newMaterial). */
function useMaterialChoice(material: Material, part: "layer" | "shape", onChange: (material: Material) => void) {
  const [given, setGiven] = useState<Partial<Record<Material["kind"], Material>>>({});
  return (kind: Material["kind"]) => {
    if (kind === material.kind) return;
    setGiven({ ...given, [material.kind]: material });
    onChange(given[kind] ?? newMaterial(kind, part));
  };
}

/** A material's values on its part's row: an elastic one's Vs, Vp and density (Vp/Vs and Poisson's
 * ratio on their hover), or a soil's type, N and the share of its contacts that do not slip, its
 * grains and pores folded under them. */
function MaterialValues({
  material,
  refusals,
  soils,
  onChange,
}: {
  material: Material;
  refusals: Refusal[];
  soils: readonly SoilChoice[] | null;
  onChange(material: Material): void;
}) {
  const placesOfElastic = ["shear_velocity_m_per_s", "compressional_velocity_m_per_s", "density_kg_per_m3", "material"];
  return (
    <div className="part-values">
      {material.kind === "elastic" ? (
        <ElasticValues
          material={material}
          refusals={refusals.filter((refusal) => placesOfElastic.includes(String(refusal.place[0])))}
          onChange={onChange}
        />
      ) : (
        <SoilValues material={material} soils={soils} onChange={onChange} />
      )}
    </div>
  );
}

function ElasticValues({
  material,
  refusals,
  onChange,
}: {
  material: Elastic;
  refusals: Refusal[];
  onChange(material: Elastic): void;
}) {
  const ratio = material.compressional_velocity_m_per_s / material.shear_velocity_m_per_s;
  const poisson = (ratio * ratio - 2) / (2 * (ratio * ratio - 1));
  const ratios = Number.isFinite(poisson) ? `Vp/Vs ${ratio.toFixed(2)}, Poisson's ratio ${poisson.toFixed(2)}` : undefined;
  const set = (key: "shear_velocity_m_per_s" | "compressional_velocity_m_per_s" | "density_kg_per_m3") => (value: number) =>
    onChange({ ...material, [key]: value });
  // Vp's refusal holds the bound between Vs and Vp too (the material's own).
  const vpRefused = refusedClass(refusals, "compressional_velocity_m_per_s") ?? refusedClass(refusals, "material");
  return (
    <>
      <Value label="Vs">
        <NumberInput
          aria-label="Vs"
          title={["The shear waves' velocity", ratios].filter(Boolean).join("\n")}
          unit="m/s"
          gt={0}
          step={10}
          takenOnLeave
          className={refusedClass(refusals, "shear_velocity_m_per_s")}
          value={material.shear_velocity_m_per_s}
          onChange={set("shear_velocity_m_per_s")}
        />
      </Value>
      <Value label="Vp">
        <NumberInput
          aria-label="Vp"
          title={["The compressional waves' velocity", ratios].filter(Boolean).join("\n")}
          unit="m/s"
          gt={0}
          step={10}
          takenOnLeave
          className={vpRefused}
          value={material.compressional_velocity_m_per_s}
          onChange={set("compressional_velocity_m_per_s")}
        />
      </Value>
      <Value label="ρ">
        <NumberInput
          aria-label="Density"
          title="Its density, its mass a volume"
          unit="kg/m³"
          gt={0}
          step={10}
          takenOnLeave
          className={refusedClass(refusals, "density_kg_per_m3")}
          value={material.density_kg_per_m3}
          onChange={set("density_kg_per_m3")}
        />
      </Value>
    </>
  );
}

/** A soil: its type, or its own properties (a type's shown, and one of them edited making the
 * soil its own), its N and the share of its contacts that do not slip; its grains and pores
 * folded. */
function SoilValues({
  material,
  soils,
  onChange,
}: {
  material: Soil;
  soils: readonly SoilChoice[] | null;
  onChange(material: Soil): void;
}) {
  const own = typeof material.soil !== "string";
  const properties =
    typeof material.soil === "string" ? (soils?.find((one) => one.type === material.soil)?.properties ?? null) : material.soil;
  const set = (key: keyof SoilProperties) => (value: number) =>
    properties !== null && onChange({ ...material, soil: { ...properties, [key]: value } });
  const silt = properties === null ? 0 : Number((1 - properties.sand_fraction - properties.clay_fraction).toFixed(3));
  return (
    <>
      <select
        className="part-soil"
        aria-label="Soil type"
        data-tip="The soil's type: its grains' and pores' properties, sigpipe's"
        value={own ? OWN : (material.soil as SoilType)}
        onChange={(event) =>
          onChange({ ...material, soil: event.target.value === OWN ? (properties ?? material.soil) : (event.target.value as SoilType) })
        }
      >
        {(soils ?? []).map((one) => (
          <option key={one.type} value={one.type}>
            {one.name}
          </option>
        ))}
        <option value={OWN} disabled={properties === null}>
          Own soil
        </option>
      </select>
      <Value label="N">
        <NumberInput
          aria-label="N"
          title={COORDINATION_NUMBER_TIP}
          whole
          min={1}
          takenOnLeave
          value={material.coordination_number}
          onChange={(number) => onChange({ ...material, coordination_number: number })}
        />
      </Value>
      <Value label="Fixed">
        <NumberInput
          aria-label="Non-slipping"
          title="The share of its grains' contacts that do not slip (Hertz and Mindlin's frame)"
          min={0}
          max={1}
          step={0.05}
          takenOnLeave
          value={material.non_slipping_fraction}
          onChange={(fraction) => onChange({ ...material, non_slipping_fraction: fraction })}
        />
      </Value>
      {properties !== null && (
        <details className="part-grains">
          <summary>
            Grains and pores: {own ? "its own" : `${soilName(material, soils)}'s (Carsel and Parrish, 1988)`}, silt {silt}
          </summary>
          <Fields min={120}>
            {PROPERTIES.map(([key, label, unit, meaning, bounds]) => (
              <NumberField
                key={key}
                label={label}
                unit={unit}
                {...bounds}
                step={0.01}
                takenOnLeave
                title={own ? meaning : `${meaning}. Editing it makes the soil its own.`}
                value={properties[key]}
                onChange={set(key)}
              />
            ))}
          </Fields>
        </details>
      )}
    </>
  );
}

/** An interface's row, between the two layers it parts: its number, its smoothness, its points
 * folded (unfolded while it is chosen), and its removal, which merges the layer under it into the
 * one over it. */
function InterfaceRow(props: {
  index: number;
  curve: SectionCurve;
  chosen: boolean;
  point: number | undefined;
  refusals: Refusal[];
  onSelect(): void;
  onChange(changes: Partial<SectionCurve>): void;
  onRemovePoint(point: number): void;
  onRemove(): void;
}) {
  const { index, curve, chosen, refusals, onSelect } = props;
  const listed = refusedAt(refusals, []);
  return (
    <li
      className={chosen ? "interface-row chosen" : "interface-row"}
      onPointerDown={chosen ? undefined : onSelect}
      onFocus={chosen ? undefined : onSelect}
    >
      <details open={chosen || undefined}>
        <summary>
          <span className="interface-name">Interface {index + 1}</span>
          <span className="part-kind">
            {curve.points_m.length} point{curve.points_m.length === 1 ? "" : "s"}
          </span>
        </summary>
        <PointsTable
          pointsM={curve.points_m}
          chosen={props.point}
          least={1}
          alongTheLine
          what="Point"
          onChange={(points_m) => props.onChange({ points_m })}
          onRemove={props.onRemovePoint}
        />
      </details>
      <span className="row-actions">
        <Toggle
          label="Smooth"
          title="Its points joined by a smooth curve, or by straight lines"
          checked={curve.smooth}
          onChange={(smooth) => props.onChange({ smooth })}
        />
        <button
          type="button"
          aria-label={`Remove interface ${index + 1}`}
          data-tip="Remove it: the layer under it merges into the one over it, whose values stay"
          onClick={props.onRemove}
        >
          <CrossIcon size={14} />
        </button>
      </span>
      {listed.length > 0 && (
        <ul className="part-refusals" role="alert">
          {listed.map((error) => (
            <li key={error}>{error}</li>
          ))}
        </ul>
      )}
    </li>
  );
}

/** A shape's geometry: an outline's points and smoothness, or a shape's centre and size (an
 * ellipse's and a rectangle's angle). */
function ShapeFields({
  shape,
  point,
  onChange,
  onRemovePoint,
}: {
  shape: Shape;
  point: number | undefined;
  onChange(changes: Partial<Shape>): void;
  onRemovePoint(point: number): void;
}) {
  const center = (axis: 0 | 1) => (valueM: number) => {
    if (!("center_m" in shape)) return;
    const movedM: Point = [...shape.center_m];
    movedM[axis] = valueM;
    onChange({ center_m: movedM });
  };
  const pair = (key: "radii_m" | "size_m", axis: 0 | 1) => (valueM: number) => {
    if (!(key in shape)) return;
    const givenM = [...(shape as unknown as Record<string, [number, number]>)[key]] as [number, number];
    givenM[axis] = valueM;
    onChange({ [key]: givenM } as Partial<Shape>);
  };
  const centerFields = "center_m" in shape && (
    <>
      <NumberField title="Where its centre is along the line" label="Centre x" unit="m" takenOnLeave value={shape.center_m[0]} onChange={center(0)} />
      <NumberField title="How deep its centre is" label="Centre depth" unit="m" takenOnLeave value={shape.center_m[1]} onChange={center(1)} />
    </>
  );
  switch (shape.kind) {
    case "outline":
      return (
        <div className="part-fields">
          <Toggle
            label="Smooth"
            title="Its points joined by a smooth curve, or by straight lines"
            checked={shape.smooth}
            onChange={(smooth) => onChange({ smooth })}
          />
          <PointsTable
            pointsM={shape.points_m}
            chosen={point}
            least={3}
            alongTheLine={false}
            what="Point"
            onChange={(points_m) => onChange({ points_m })}
            onRemove={onRemovePoint}
          />
        </div>
      );
    case "circle":
      return (
        <Fields min={120}>
          {centerFields}
          <NumberField
            title="The circle's radius"
            label="Radius"
            unit="m"
            gt={0}
            takenOnLeave
            value={shape.radius_m}
            onChange={(radiusM) => onChange({ radius_m: radiusM })}
          />
        </Fields>
      );
    case "ellipse":
    case "rectangle": {
      const key = shape.kind === "ellipse" ? "radii_m" : "size_m";
      const [acrossM, downM] = shape.kind === "ellipse" ? shape.radii_m : shape.size_m;
      return (
        <Fields min={120}>
          {centerFields}
          <NumberField
            title="How wide it is across, before it is turned (an ellipse: its radius)"
            label={shape.kind === "ellipse" ? "Radius across" : "Width"}
            unit="m"
            gt={0}
            takenOnLeave
            value={acrossM}
            onChange={pair(key, 0)}
          />
          <NumberField
            title="How tall it is downwards, before it is turned (an ellipse: its radius)"
            label={shape.kind === "ellipse" ? "Radius down" : "Height"}
            unit="m"
            gt={0}
            takenOnLeave
            value={downM}
            onChange={pair(key, 1)}
          />
          <NumberField
            title="How far it is turned, clockwise"
            label="Angle"
            unit="°"
            takenOnLeave
            value={shape.angle_degrees}
            onChange={(angleDegrees) => onChange({ angle_degrees: angleDegrees })}
          />
        </Fields>
      );
    }
  }
}

/** Points as rows of numbers (x along the line and depth, m), the chosen one marked, each removed
 * by its button (`least` are kept). `what` names a point for its row ("Point 2"). Where the
 * points go `alongTheLine` (an interface's, a curve's) they are put in order of x when one is
 * typed. */
function PointsTable(props: {
  pointsM: Point[];
  chosen: number | undefined;
  least: number;
  alongTheLine: boolean;
  what: string;
  onChange(pointsM: Point[]): void;
  onRemove(point: number): void;
}) {
  const { pointsM, chosen, least, alongTheLine, what, onChange, onRemove } = props;
  const set = (i: number, toM: Point) => {
    const moved = pointsM.map((given, j) => (j === i ? toM : given));
    onChange(alongTheLine ? moved.sort((a, b) => a[0] - b[0]) : moved);
  };
  return (
    <table className="points">
      <thead>
        <tr>
          <th scope="col">x (m)</th>
          <th scope="col">Depth (m)</th>
          <th />
        </tr>
      </thead>
      <tbody>
        {pointsM.map(([xM, depthM], i) => (
          <tr key={i} className={i === chosen ? "chosen" : undefined}>
            <td>
              <NumberInput
                aria-label={`${what} ${i + 1}: x`}
                title="Along the line"
                unit="m"
                takenOnLeave
                value={xM}
                onChange={(value) => set(i, [value, depthM])}
              />
            </td>
            <td>
              <NumberInput
                aria-label={`${what} ${i + 1}: depth`}
                title="Under the section's top"
                unit="m"
                takenOnLeave
                value={depthM}
                onChange={(value) => set(i, [xM, value])}
              />
            </td>
            <td>
              <button
                type="button"
                className="ghost icon"
                aria-label={`Remove ${what.toLowerCase()} ${i + 1}`}
                disabled={pointsM.length <= least}
                onClick={() => onRemove(i)}
              >
                <CrossIcon size={14} />
              </button>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** What each curve says of itself, and how its points are named. */
const CURVES: Record<CurveName, { title: string; note: string; none: string; draw: string; what: string }> = {
  surface: {
    title: "Surface",
    note: "The ground's top: the receivers and the shots stand on it, and the cells above it are empty. Depths are below the section's top.",
    none: "None drawn: the ground's top is flat, at the section's top.",
    draw: "Draw the surface",
    what: "Surface point",
  },
  water_table: {
    title: "Water table",
    note: "The soils are saturated under it: their Vs, Vp and density come from their rock physics. An elastic layer or shape is dry, whatever its depth.",
    none: "None drawn: a soil needs one.",
    draw: "Draw the water table",
    what: "Water table point",
  },
};

/** The curve `name` (the surface, the water table) as a part of the panel: where none is drawn,
 * how to draw it; else its smoothness, its points and its removal. */
function CurveFields(props: {
  name: CurveName;
  drawing: DrawingAndLine;
  selection: Selection;
  refusals: Refusal[];
  onEdit(next: DrawingAndLine): void;
  onTool(tool: Tool): void;
}) {
  const { name, drawing, selection, refusals, onEdit, onTool } = props;
  const { title, note, none, draw, what } = CURVES[name];
  const curve = drawing.drawing[name];
  const at: CurveAt = { kind: name };
  const refused = refusedAt(refusals, ["drawing", name]);
  return (
    <Group title={title} note={note}>
      {curve == null ? (
        <>
          <p className="note">{none}</p>
          <button type="button" className="secondary" onClick={() => onTool(name)}>
            {draw}
          </button>
        </>
      ) : (
        <>
          <Toggle
            label="Smooth"
            title="Its points joined by a smooth curve, or by straight lines"
            checked={curve.smooth}
            onChange={(smooth) => onEdit(editCurve(drawing, at, { smooth }))}
          />
          <PointsTable
            pointsM={curve.points_m}
            chosen={selection?.kind === name ? selection.point : undefined}
            least={1}
            alongTheLine
            what={what}
            onChange={(points_m) => onEdit(editCurve(drawing, at, { points_m }))}
            onRemove={(point) => onEdit(removeCurvePoint(drawing, at, point))}
          />
          {refused.length > 0 && (
            <Failed title={`The ${title.toLowerCase()} is refused`}>
              <ul>
                {refused.map((error) => (
                  <li key={error}>{error}</li>
                ))}
              </ul>
            </Failed>
          )}
          <button type="button" className="danger" onClick={() => onEdit(setCurve(drawing, name, null))}>
            Remove the {title.toLowerCase()}
          </button>
        </>
      )}
    </Group>
  );
}
