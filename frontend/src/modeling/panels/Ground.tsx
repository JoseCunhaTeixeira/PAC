// The ground: its layers, top first, each its values on its row, and between two layers their
// interface (its points folded; removing it merges the layer under it into the one over it); the
// half-space last, which nothing removes. Over them its shapes, the first on top, each hiding what
// it covers. Then the surface and the water table (where a soil is), and the quality factor.

import { Fragment, type ReactNode, useEffect, useRef, useState } from "react";
import { ArrowDownIcon, ArrowUpIcon, CrossIcon, ScissorsIcon, OutlineIcon } from "../../kit/icons";
import { Card, Empty, Fields, NumberField, NumberInput, Refusals, TextInput, Toggle } from "../../kit/kit";
import { bound, type Bounds } from "../../kit/numbers";
import { COORDINATION_NUMBER_TIP } from "../../plots/PetroSectionCanvas";
import type { Place, Refusal } from "../../api";
import { isWithin, namedIn, refusedAt, rowWorded, within, worded } from "../api";
import { coordinationNumberCaution, densityCaution, qualityFactorCaution } from "../cautions";
import { shearVelocityColor } from "../colors";
import {
  editInterface,
  editLayer,
  editShape,
  moveShape,
  newMaterial,
  removeInterfacePoint,
  removeInterface,
  removeOutlinePoint,
  removeShape,
  setInterface,
  splitLayer,
  withQualityFactor,
} from "../edit";
import { type InterfaceAt, type InterfaceName, hasSoil, kindsAllowed, type Point, soilColor, soilName } from "../model";
import type { Selection, Tool } from "../Section";
import { Group, Value } from "./Group";
import type {
  SchemaAnyShape as Shape,
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaElastic as Elastic,
  SchemaMaterial as Material,
  SchemaPreview as Preview,
  SchemaInterface as Interface,
  SchemaSoil as Soil,
  SchemaSoilChoice as SoilChoice,
  SchemaSoilProperties as SoilProperties,
  SchemaSoilType as SoilType,
} from "../../schema";

// The Type field's choice for a soil of its own properties.
const OWN = "own";
// A soil's properties as the panel asks them: each its label, unit, meaning and bounds (sigpipe's).
const PROPERTIES: [keyof SoilProperties, string, string | undefined, string, Bounds][] = [
  ["sand_fraction", "Sand", undefined, "Sand fraction of the grains", { min: 0, max: 1 }],
  ["clay_fraction", "Clay", undefined, "Clay fraction of the grains", { min: 0, max: 1 }],
  ["porosity", "Porosity", undefined, "Pore volume fraction", { gt: 0, lt: 1 }],
  ["van_genuchten_alpha_per_m", "van Genuchten α", "1/m", "Inverse of the air-entry suction head", { gt: 0 }],
  ["van_genuchten_n", "van Genuchten n", undefined, "Spread of the pore sizes", { gt: 1 }],
  ["residual_water_content", "Residual water", undefined, "Water volume fraction kept when dry", { min: 0 }],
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
  // A part's colour, as the section paints it: an elastic one's Vs, a soil's its soil's (sigpipe's,
  // null until the server names it).
  const swatch = ({ name, material }: { name: string; material: Material }) =>
    material.kind === "elastic"
      ? shearVelocityColor(
          material.shear_velocity_m_per_s,
          picture?.min_shear_velocity_m_per_s ?? null,
          picture?.max_shear_velocity_m_per_s ?? null,
        )
      : soilColor(preview, name);
  const isChosen = (kind: "layer" | "interface" | "shape", index: number) =>
    selection !== null && selection.kind === kind && selection.index === index;
  const chosenPoint = (kind: "interface" | "shape", index: number) =>
    selection !== null && selection.kind === kind && selection.index === index ? selection.point : undefined;
  const last = drawn.layers.length - 1;
  // What the server refuses with no part or field of the panel to say it (the ground's own, its
  // cells with no ground), atop it.
  const atop = refusals.filter((refusal) => !saidOnAPart(drawing, refusal)).map((refusal) => worded(refusal, namedIn(drawing)));
  return (
    <div className="inspector">
      <Refusals reasons={atop} />
      <Card
        title="Layers"
        hint="Top first. The half-space is last."
        className="strata"
      >
        {drawn.background ? (
          <p className="note">
            The {drawn.background.kind} in <code>{drawn.background.path}</code> replaces the layers. Shapes go over it.
          </p>
        ) : (
          <ol aria-label="Layers, the top one first">
            {drawn.layers.map((layer, i) => (
              <Fragment key={i}>
                {i > 0 && (
                  <InterfaceRow
                    index={i - 1}
                    interface={drawn.interfaces[i - 1]}
                    chosen={isChosen("interface", i - 1)}
                    point={chosenPoint("interface", i - 1)}
                    refusals={within(refusals, ["drawing", "interfaces", i - 1])}
                    onSelect={() => onSelect({ kind: "interface", index: i - 1 })}
                    onChange={(changes) => onEdit(editInterface(drawing, { kind: "interface", index: i - 1 }, changes))}
                    onRemovePoint={(point) => onEdit(removeInterfacePoint(drawing, { kind: "interface", index: i - 1 }, point))}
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
                  kinds={kindsAllowed(drawn.layers, i)}
                  color={swatch(layer)}
                  chosen={isChosen("layer", i)}
                  refusals={within(refusals, ["drawing", "layers", i])}
                  soils={soils}
                  onSelect={() => onSelect({ kind: "layer", index: i })}
                  onChange={(changes) => onEdit(editLayer(drawing, i, changes))}
                  actions={
                    <button
                      type="button"
                      aria-label={`Split ${layer.name}`}
                      data-tip="Split in two at mid-depth"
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
      <Card title="Shapes" hint="Over the layers. The first shape is on top." className="strata">
        {drawn.shapes.length ? (
          <ol aria-label="Shapes, the top one first">
            {drawn.shapes.map((shape, i) => (
              <PartRow
                key={i}
                what={shape.kind}
                name={shape.name}
                material={shape.material}
                color={swatch(shape)}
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
                      data-tip="Move up, over more shapes"
                      disabled={i === 0}
                      onClick={() => order(i, i - 1)}
                    >
                      <ArrowUpIcon size={14} />
                    </button>
                    <button
                      type="button"
                      aria-label={`Move ${shape.name} down`}
                      data-tip="Move down, under more shapes"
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
            Draw one with the tools on the left.
          </Empty>
        )}
      </Card>
      <InterfaceFields name="surface" drawing={drawing} selection={selection} refusals={refusals} onEdit={onEdit} onTool={onTool} />
      {(hasSoil(drawn) || drawn.water_table != null) && (
        <InterfaceFields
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
        note="Empty means elastic, with no attenuation."
      >
        <NumberField
          label="Q"
          optional="elastic"
          gt={0}
          takenOnLeave
          title="Every layer's shear Q, at 10 Hz"
          value={drawing.line.quality_factor ?? Number.NaN}
          error={refusedAt(refusals, ["line", "quality_factor"])[0]}
          warning={qualityFactorCaution(drawing.line.quality_factor ?? null)}
          onChange={(qualityFactor) => onEdit(withQualityFactor(drawing, bound(qualityFactor)))}
        />
      </Group>
    </div>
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
  /** The kinds it may be: a layer's, soils on top, elastic below (kindsAllowed); a shape's any. */
  kinds?: Record<Material["kind"], boolean>;
  /** Its colour (null: a soil not named yet, hatched). */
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
  const { what, name, material, kinds, color, chosen, refusals, onSelect, onChange } = props;
  const row = useRef<HTMLLIElement>(null);
  // The row chosen brought into view within the panel's own scroll, the page staying where it is
  // (scrollIntoView would scroll it too: a row chosen as the drawing opens moved the page).
  useEffect(() => {
    const shown = row.current;
    const panel = shown?.closest<HTMLElement>(".side-body");
    if (!chosen || !shown || !panel) return;
    const [rowBox, panelBox] = [shown.getBoundingClientRect(), panel.getBoundingClientRect()];
    if (rowBox.top < panelBox.top) panel.scrollTop -= panelBox.top - rowBox.top;
    else if (rowBox.bottom > panelBox.bottom) panel.scrollTop += rowBox.bottom - panelBox.bottom;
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
            title={`The ${what}'s name`}
            value={name}
            onChange={(next) => onChange({ name: next })}
          />
          {what !== "layer" && <span className="part-kind">{what}</span>}
          <select
            className="part-material"
            aria-label="What it is made of"
            data-tip="Soils on top, elastic below"
            value={material.kind}
            onChange={(event) => choose(event.target.value as Material["kind"])}
          >
            <option value="elastic" disabled={kinds?.elastic === false}>
              {kinds?.elastic === false ? "Elastic (soil below)" : "Elastic"}
            </option>
            <option value="soil" disabled={kinds?.soil === false}>
              {kinds?.soil === false ? "Soil (elastic above)" : "Soil"}
            </option>
          </select>
          <span className="row-actions">{props.actions}</span>
        </div>
        <MaterialValues material={material} refusals={refusals} soils={props.soils} onChange={setMaterial} />
        {props.children}
        <Refusals reasons={listed} />
      </div>
    </li>
  );
}

/** Whether a part or a field of the panel says `refusal` (each what is within its place): a layer's
 * and an interface's row (none over a background), a shape's, the surface's and the water table's
 * where drawn, the quality factor's. */
function saidOnAPart(drawing: DrawingAndLine, refusal: Refusal): boolean {
  const drawn = drawing.drawing;
  const places: Place[] = [
    ...(drawn.background
      ? []
      : drawn.layers.flatMap((_, i): Place[] => [["drawing", "layers", i], ...(i > 0 ? [["drawing", "interfaces", i - 1]] : [])])),
    ...drawn.shapes.map((_, i): Place => ["drawing", "shapes", i]),
    ...(["surface", "water_table"] as const).filter((name) => drawn[name] != null).map((name): Place => ["drawing", name]),
    ["line", "quality_factor"],
  ];
  return places.some((place) => isWithin(refusal, place));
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
 * ratio on their hover), or a soil's type, N and the fraction of its contacts that do not slip, its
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
  const shearMPerS = material.shear_velocity_m_per_s;
  const compressionalMPerS = material.compressional_velocity_m_per_s;
  // Vp above Vs·√2, as sigpipe's elastic materials: each field bounded by the other, and Poisson's
  // ratio said where it has one.
  const ratio = compressionalMPerS / shearMPerS;
  const poisson = (ratio * ratio - 2) / (2 * (ratio * ratio - 1));
  const ratios = ratio > Math.SQRT2 ? `Vp/Vs ${ratio.toFixed(2)}, Poisson's ratio ${poisson.toFixed(2)}` : undefined;
  const set = (key: "shear_velocity_m_per_s" | "compressional_velocity_m_per_s" | "density_kg_per_m3") => (value: number) =>
    onChange({ ...material, [key]: value });
  // Vp's refusal holds the bound between Vs and Vp too (the material's own).
  const vpRefused = refusedClass(refusals, "compressional_velocity_m_per_s") ?? refusedClass(refusals, "material");
  return (
    <>
      <Value label="Vs">
        <NumberInput
          aria-label="Vs"
          title={["Shear wave velocity", ratios].filter(Boolean).join("\n")}
          unit="m/s"
          gt={0}
          lt={compressionalMPerS / Math.SQRT2}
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
          title={["Compressional wave velocity", ratios].filter(Boolean).join("\n")}
          unit="m/s"
          gt={shearMPerS * Math.SQRT2}
          step={10}
          takenOnLeave
          className={vpRefused}
          value={material.compressional_velocity_m_per_s}
          onChange={set("compressional_velocity_m_per_s")}
        />
      </Value>
      <Value label="ρ" warning={densityCaution(material.density_kg_per_m3)}>
        <NumberInput
          aria-label="Density"
          title="Density"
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
 * soil its own), its N and the fraction of its contacts that do not slip; its grains and pores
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
        data-tip="Sets the grains and pores"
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
      <Value label="N" warning={coordinationNumberCaution(material.coordination_number)}>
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
      <Value label="Non-slipping fraction">
        <NumberInput
          aria-label="Non-slipping fraction"
          title="Fraction of grain contacts not slipping"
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
            Grains and pores: {own ? "own values" : `${soilName(material, soils)} (Carsel and Parrish, 1988)`}, silt {silt}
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
                title={own ? meaning : `${meaning}. Editing it makes an own soil`}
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
  interface: Interface;
  chosen: boolean;
  point: number | undefined;
  refusals: Refusal[];
  onSelect(): void;
  onChange(changes: Partial<Interface>): void;
  onRemovePoint(point: number): void;
  onRemove(): void;
}) {
  const { index, chosen, refusals, onSelect } = props;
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
            {props.interface.points_m.length} point{props.interface.points_m.length === 1 ? "" : "s"}
          </span>
        </summary>
        <PointsTable
          pointsM={props.interface.points_m}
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
          title="A smooth interface, or straight lines"
          checked={props.interface.smooth}
          onChange={(smooth) => props.onChange({ smooth })}
        />
        <button
          type="button"
          aria-label={`Remove interface ${index + 1}`}
          data-tip="Remove it. The layer above extends down"
          onClick={props.onRemove}
        >
          <CrossIcon size={14} />
        </button>
      </span>
      <Refusals reasons={listed} />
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
      <NumberField title="Horizontal position of the center" label="Center x" unit="m" takenOnLeave value={shape.center_m[0]} onChange={center(0)} />
      <NumberField title="Depth of the center" label="Center depth" unit="m" takenOnLeave value={shape.center_m[1]} onChange={center(1)} />
    </>
  );
  switch (shape.kind) {
    case "outline":
      return (
        <div className="part-fields">
          <Toggle
            label="Smooth"
            title="A smooth outline, or straight lines"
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
            title="Size across, before rotation"
            label={shape.kind === "ellipse" ? "Radius across" : "Width"}
            unit="m"
            gt={0}
            takenOnLeave
            value={acrossM}
            onChange={pair(key, 0)}
          />
          <NumberField
            title="Size down, before rotation"
            label={shape.kind === "ellipse" ? "Radius down" : "Height"}
            unit="m"
            gt={0}
            takenOnLeave
            value={downM}
            onChange={pair(key, 1)}
          />
          <NumberField
            title="Clockwise rotation"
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
 * points go `alongTheLine` (an interface's) they are put in order of x when one is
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
                title="Horizontal position"
                unit="m"
                takenOnLeave
                value={xM}
                onChange={(value) => set(i, [value, depthM])}
              />
            </td>
            <td>
              <NumberInput
                aria-label={`${what} ${i + 1}: depth`}
                title="Depth below the section's top"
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

/** What each interface says of itself, and how its points are named. */
const INTERFACES: Record<InterfaceName, { title: string; note: string; none: string; draw: string; what: string }> = {
  surface: {
    title: "Surface",
    note: "The ground's top. Receivers and shots stand on it.",
    none: "None drawn, so the surface is flat.",
    draw: "Draw the surface",
    what: "Surface point",
  },
  water_table: {
    title: "Water table",
    note: "Soils are saturated under it. Elastic parts stay dry.",
    none: "None drawn. A soil needs one.",
    draw: "Draw the water table",
    what: "Water table point",
  },
};

/** The interface `name` (the surface, the water table) as a part of the panel: where none is drawn,
 * how to draw it; else its smoothness, its points and its removal. */
function InterfaceFields(props: {
  name: InterfaceName;
  drawing: DrawingAndLine;
  selection: Selection;
  refusals: Refusal[];
  onEdit(next: DrawingAndLine): void;
  onTool(tool: Tool): void;
}) {
  const { name, drawing, selection, refusals, onEdit, onTool } = props;
  const { title, note, none, draw, what } = INTERFACES[name];
  const current = drawing.drawing[name];
  const at: InterfaceAt = { kind: name };
  const refused = refusedAt(refusals, ["drawing", name]);
  return (
    <Group title={title} note={note}>
      {current == null ? (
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
            title="A smooth interface, or straight lines"
            checked={current.smooth}
            onChange={(smooth) => onEdit(editInterface(drawing, at, { smooth }))}
          />
          <PointsTable
            pointsM={current.points_m}
            chosen={selection?.kind === name ? selection.point : undefined}
            least={1}
            alongTheLine
            what={what}
            onChange={(points_m) => onEdit(editInterface(drawing, at, { points_m }))}
            onRemove={(point) => onEdit(removeInterfacePoint(drawing, at, point))}
          />
          <Refusals reasons={refused} />
          <button type="button" className="danger" onClick={() => onEdit(setInterface(drawing, name, null))}>
            Remove the {title.toLowerCase()}
          </button>
        </>
      )}
    </Group>
  );
}
