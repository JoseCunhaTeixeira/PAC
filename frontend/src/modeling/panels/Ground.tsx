// The ground: its regions as the section's legend (top first, each over those below it), the
// selected region's name, values and shape, or the section's frame when none is selected, its
// surface and its water table (where a region is a soil), its quality factor.

import { useState } from "react";
import { ArrowDownIcon, ArrowUpIcon, CrossIcon, StrataIcon } from "../../kit/icons";
import {
  Failed,
  Card,
  Empty,
  NumberField,
  NumberInput,
  SegmentedField,
  SelectField,
  TextField,
  Toggle,
} from "../../kit/kit";
import { bound, type Bounds } from "../../kit/numbers";
import { COORDINATION_NUMBER_TIP } from "../../plots/PetroSectionCanvas";
import { refusedAt, type Refusal, within } from "../api";
import { shearVelocityColor } from "../colors";
import {
  editCurve,
  editRegion,
  editDrawing,
  newMaterial,
  removeCurvePoint,
  removePoint,
  removeRegion,
  reorder,
  setCurve,
  withQualityFactor,
} from "../edit";
import { hasSoil, soilName } from "../model";
import type { CurveName, Point } from "../model";
import type { Selection, Tool } from "../Section";
import { Group } from "./Group";
import type {
  SchemaAnyRegion as Region,
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaElastic as Elastic,
  SchemaMaterial as Material,
  SchemaPreview as Preview,
  SchemaSoil as Soil,
  SchemaSoilChoice as SoilChoice,
  SchemaSoilProperties as SoilProperties,
  SchemaSoilType as SoilType,
} from "../../schema";

const KINDS: Record<Region["kind"], string> = {
  layer: "layer",
  body: "outline",
  circle: "circle",
  ellipse: "ellipse",
  rectangle: "rectangle",
};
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
  /** A tool taken up: the curves' parts begin their drawing. */
  onTool(tool: Tool): void;
}

export function GroundPanel({ drawing, preview, selection, refusals, soils, onSelect, onEdit, onTool }: Props) {
  const regions = drawing.drawing.regions;
  const [lowMPerS, highMPerS] = [
    preview?.shear_velocity_picture.min_shear_velocity_m_per_s ?? null,
    preview?.shear_velocity_picture.max_shear_velocity_m_per_s ?? null,
  ];
  const chosen = selection?.kind === "region" ? selection.index : -1;
  return (
    <>
      <Card title="Regions" hint="Vs in m/s, or the soil; a region covers those listed below it." className="legend">
        {regions.length ? (
          <ol aria-label="Regions, the top one first">
            {regions.map((region, i) => (
              <li key={i} className={i === chosen ? "chosen" : undefined}>
                <button type="button" className="region-row" onClick={() => onSelect({ kind: "region", index: i })}>
                  {region.material.kind === "elastic" ? (
                    <i
                      className="swatch"
                      style={{
                        background: shearVelocityColor(region.material.shear_velocity_m_per_s, lowMPerS, highMPerS),
                      }}
                    />
                  ) : (
                    <i className="swatch soil" data-tip="Its values its rock physics', by depth" />
                  )}
                  <span className="name">{region.name}</span>
                  <span className="kind">
                    {"smooth" in region && region.smooth ? "smooth " : ""}
                    {KINDS[region.kind]}
                  </span>
                  <span className="vs">
                    {region.material.kind === "elastic" ? region.material.shear_velocity_m_per_s : soilName(region.material, soils)}
                  </span>
                </button>
                <span className="order">
                  <button
                    type="button"
                    data-tip="Move up: over more regions"
                    aria-label={`Move ${region.name} up`}
                    disabled={i === 0}
                    onClick={() => move(i, i - 1)}
                  >
                    <ArrowUpIcon size={14} />
                  </button>
                  <button
                    type="button"
                    data-tip="Move down: under more regions"
                    aria-label={`Move ${region.name} down`}
                    disabled={i === regions.length - 1}
                    onClick={() => move(i, i + 1)}
                  >
                    <ArrowDownIcon size={14} />
                  </button>
                </span>
              </li>
            ))}
          </ol>
        ) : (
          <Empty icon={<StrataIcon size={20} />} title="No regions yet">
            Draw a layer, an outline or a shape with the tools on the left.
          </Empty>
        )}
      </Card>
      {chosen >= 0 && regions[chosen] ? (
        <RegionFields
          key={chosen}
          region={regions[chosen]}
          refusals={within(refusals, ["drawing", "regions", chosen])}
          soils={soils}
          point={selection?.kind === "region" ? selection.point : undefined}
          onChange={(changes) => onEdit(editRegion(drawing, chosen, changes))}
          onRemovePoint={(point) => onEdit(removePoint(drawing, chosen, point))}
          onRemove={() => {
            onSelect(null);
            onEdit(removeRegion(drawing, chosen));
          }}
        />
      ) : (
        <FrameFields drawing={drawing} onEdit={onEdit} />
      )}
      <CurveFields name="surface" drawing={drawing} selection={selection} refusals={refusals} onEdit={onEdit} onTool={onTool} />
      {(hasSoil(drawing.drawing) || drawing.drawing.water_table !== null) && (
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

  function move(from: number, to: number) {
    onEdit(reorder(drawing, from, to));
    onSelect({ kind: "region", index: to });
  }
}

/** The selected region: its name and smoothness, its material, what the server refused of it
 * (`refusals`: its own, their places within it), its shape, and its removal. */
function RegionFields(props: {
  region: Region;
  refusals: Refusal[];
  soils: readonly SoilChoice[] | null;
  point: number | undefined;
  onChange(changes: Partial<Region>): void;
  onRemovePoint(point: number): void;
  onRemove(): void;
}) {
  const { region, refusals, soils, onChange } = props;
  // Its refusals listed under its fields: those an elastic material's fields show left out.
  const listed = refusedAt(
    region.material.kind === "elastic"
      ? refusals.filter((refusal) => !ELASTIC_PLACES.includes(String(refusal.place[0])))
      : refusals,
    [],
  );
  // The material of each kind last given while the region is selected, back when chosen again.
  const [given, setGiven] = useState<Partial<Record<Material["kind"], Material>>>({});
  const choose = (kind: Material["kind"]) => {
    if (kind === region.material.kind) return;
    setGiven({ ...given, [region.material.kind]: region.material });
    onChange({ material: given[kind] ?? newMaterial(kind, region.kind) });
  };
  return (
    <div className="inspector">
      <Group title={`The ${KINDS[region.kind]}`}>
        <TextField title="The region's name, as the list and the files say it" label="Name" value={region.name} onChange={(name) => onChange({ name })} />
        {(region.kind === "layer" || region.kind === "body") && (
          <Toggle
            label="Smooth"
            title="Its points joined by a smooth curve, or by straight lines"
            checked={region.smooth}
            onChange={(smooth) => onChange({ smooth })}
          />
        )}
      </Group>
      {region.material.kind === "elastic" ? (
        <ElasticFields
          material={region.material}
          refusals={refusals}
          onChoose={choose}
          onChange={(material) => onChange({ material })}
        />
      ) : (
        <SoilFields material={region.material} soils={soils} onChoose={choose} onChange={(material) => onChange({ material })} />
      )}
      {listed.length > 0 && (
        <Failed title={`The ${KINDS[region.kind]} is refused`}>
          <ul>
            {listed.map((error) => (
              <li key={error}>{error}</li>
            ))}
          </ul>
        </Failed>
      )}
      <Shape {...props} />
      <button type="button" className="danger" onClick={props.onRemove}>
        Remove {region.name}
      </button>
    </div>
  );
}

/** The material's kind, chosen: elastic, or a soil. */
function Kind({ kind, onChoose }: { kind: Material["kind"]; onChoose(kind: Material["kind"]): void }) {
  return (
    <SegmentedField
      title="What the region is made of: an elastic material (its velocities and density) or a soil (its grains, converted by rock physics)"
      label="Kind"
      value={kind}
      options={[
        { value: "elastic", label: "Elastic" },
        { value: "soil", label: "Soil" },
      ]}
      onChange={onChoose}
    />
  );
}

// Where an elastic material's refusals are, within its region: at each of its fields, and at the
// material itself, the bound sigpipe sets between them (Vp above Vs·√2).
const ELASTIC_PLACES = ["shear_velocity_m_per_s", "compressional_velocity_m_per_s", "density_kg_per_m3", "material"];

/** An elastic material's velocities and density, the server's refusal of each under it (the
 * material's own, its bound between Vs and Vp, under Vp), and their ratios. */
function ElasticFields({
  material,
  refusals,
  onChoose,
  onChange,
}: {
  material: Elastic;
  refusals: Refusal[];
  onChoose(kind: Material["kind"]): void;
  onChange(material: Elastic): void;
}) {
  const ratio = material.compressional_velocity_m_per_s / material.shear_velocity_m_per_s;
  const poisson = (ratio * ratio - 2) / (2 * (ratio * ratio - 1));
  const set = (key: "shear_velocity_m_per_s" | "compressional_velocity_m_per_s" | "density_kg_per_m3") => (value: number) =>
    onChange({ ...material, [key]: value });
  const refused = (place: string) => refusedAt(refusals, [place])[0];
  return (
    <Group
      title="Material"
      note={Number.isFinite(poisson) && <>{`Vp/Vs ${ratio.toFixed(2)}, Poisson's ratio ${poisson.toFixed(2)}`}</>}
    >
      <Kind kind="elastic" onChoose={onChoose} />
      <NumberField
        label="Vs"
        unit="m/s"
        gt={0}
        step={10}
        takenOnLeave
        title="The shear waves' velocity"
        value={material.shear_velocity_m_per_s}
        error={refused("shear_velocity_m_per_s")}
        onChange={set("shear_velocity_m_per_s")}
      />
      <NumberField
        label="Vp"
        unit="m/s"
        gt={0}
        step={10}
        takenOnLeave
        title="The compressional waves' velocity"
        value={material.compressional_velocity_m_per_s}
        error={refused("compressional_velocity_m_per_s") ?? refused("material")}
        onChange={set("compressional_velocity_m_per_s")}
      />
      <NumberField
        label="Density"
        unit="kg/m³"
        gt={0}
        step={10}
        takenOnLeave
        title="Its mass a volume"
        value={material.density_kg_per_m3}
        error={refused("density_kg_per_m3")}
        onChange={set("density_kg_per_m3")}
      />
    </Group>
  );
}

/** A soil: its type, or its own properties (a type's shown, and one of them edited making the
 * soil its own), its N and the share of its contacts that do not slip. */
function SoilFields({
  material,
  soils,
  onChoose,
  onChange,
}: {
  material: Soil;
  soils: readonly SoilChoice[] | null;
  onChoose(kind: Material["kind"]): void;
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
      <Group
        title="Material"
        note="Its Vs, Vp and density come from its rock physics, column by column: from its depth under the surface and the water table, which it needs (draw it with the Water table tool)."
      >
        <Kind kind="soil" onChoose={onChoose} />
        <SelectField
          title="The soil's type: its grains' and pores' properties, sigpipe's"
          label="Type"
          value={own ? OWN : (material.soil as SoilType)}
          onChange={(soil) => onChange({ ...material, soil: soil === OWN ? (properties ?? material.soil) : (soil as SoilType) })}
        >
          {(soils ?? []).map((one) => (
            <option key={one.type} value={one.type}>
              {one.name}
            </option>
          ))}
          <option value={OWN} disabled={properties === null}>
            Own soil
          </option>
        </SelectField>
        <NumberField
          label="N"
          whole
          min={1}
          takenOnLeave
          title={COORDINATION_NUMBER_TIP}
          value={material.coordination_number}
          onChange={(number) => onChange({ ...material, coordination_number: number })}
        />
        <NumberField
          label="Non-slipping"
          min={0}
          max={1}
          step={0.05}
          takenOnLeave
          title="The share of its grains' contacts that do not slip (Hertz and Mindlin's frame)"
          value={material.non_slipping_fraction}
          onChange={(fraction) => onChange({ ...material, non_slipping_fraction: fraction })}
        />
      </Group>
      {properties !== null && (
        <Group
          title="Grains and pores"
          note={
            <>
              {own ? "Its own" : `${soilName(material, soils)}'s (Carsel and Parrish, 1988)`}: silt {silt}, the rest of its grains.
              {own ? "" : " Editing one makes the soil its own."}
            </>
          }
        >
          {PROPERTIES.map(([key, label, unit, meaning, bounds]) => (
            <NumberField
              key={key}
              label={label}
              unit={unit}
              {...bounds}
              step={0.01}
              takenOnLeave
              title={meaning}
              value={properties[key]}
              onChange={set(key)}
            />
          ))}
        </Group>
      )}
    </>
  );
}

function Shape({ region, point, onChange, onRemovePoint }: Parameters<typeof RegionFields>[0]) {
  const center = (axis: 0 | 1) => (valueM: number) => {
    if (!("center_m" in region)) return;
    const movedM: Point = [...region.center_m];
    movedM[axis] = valueM;
    onChange({ center_m: movedM });
  };
  const pair = (key: "radii_m" | "size_m", axis: 0 | 1) => (valueM: number) => {
    if (!(key in region)) return;
    const givenM = [...(region as unknown as Record<string, [number, number]>)[key]] as [number, number];
    givenM[axis] = valueM;
    onChange({ [key]: givenM } as Partial<Region>);
  };
  switch (region.kind) {
    case "layer":
    case "body":
      return (
        <Group
          title={region.kind === "layer" ? "Its base, left to right" : "Its outline, in order"}
          note="Drag the points on the section, or type them here."
        >
          <PointsTable
            pointsM={region.points_m}
            chosen={point}
            least={region.kind === "layer" ? 1 : 3}
            alongTheLine={region.kind === "layer"}
            what="Point"
            onChange={(points_m) => onChange({ points_m })}
            onRemove={onRemovePoint}
          />
        </Group>
      );
    case "circle":
      return (
        <Group title="Where it is">
          <NumberField title="Where the circle's centre is along the line" label="Centre x" unit="m" takenOnLeave value={region.center_m[0]} onChange={center(0)} />
          <NumberField title="How deep the circle's centre is" label="Centre depth" unit="m" takenOnLeave value={region.center_m[1]} onChange={center(1)} />
          <NumberField
            title="The circle's radius"
            label="Radius"
            unit="m"
            gt={0}
            takenOnLeave
            value={region.radius_m}
            onChange={(radiusM) => onChange({ radius_m: radiusM })}
          />
        </Group>
      );
    case "ellipse":
    case "rectangle": {
      const key = region.kind === "ellipse" ? "radii_m" : "size_m";
      const [acrossM, downM] = region.kind === "ellipse" ? region.radii_m : region.size_m;
      return (
        <Group title="Where it is" note="Turned clockwise as drawn.">
          <NumberField title="Where the shape's centre is along the line" label="Centre x" unit="m" takenOnLeave value={region.center_m[0]} onChange={center(0)} />
          <NumberField title="How deep the shape's centre is" label="Centre depth" unit="m" takenOnLeave value={region.center_m[1]} onChange={center(1)} />
          <NumberField
            title="How wide the shape is across, before it is turned (an ellipse: its radius)"
            label={region.kind === "ellipse" ? "Radius across" : "Width"}
            unit="m"
            gt={0}
            takenOnLeave
            value={acrossM}
            onChange={pair(key, 0)}
          />
          <NumberField
            title="How tall the shape is downwards, before it is turned (an ellipse: its radius)"
            label={region.kind === "ellipse" ? "Radius down" : "Height"}
            unit="m"
            gt={0}
            takenOnLeave
            value={downM}
            onChange={pair(key, 1)}
          />
          <NumberField
            title="How far the shape is turned, clockwise"
            label="Angle"
            unit="°"
            takenOnLeave
            value={region.angle_degrees}
            onChange={(angleDegrees) => onChange({ angle_degrees: angleDegrees })}
          />
        </Group>
      );
    }
  }
}

/** Points as rows of numbers (x along the line and depth, m), the chosen one marked, each removed
 * by its button (`least` are kept). `what` names a point for its row ("Point 2"). Where the
 * points go `alongTheLine` (a base's, a curve's) they are put in order of x when one is typed. */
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
    note: "The soils are saturated under it: their Vs, Vp and density come from their rock physics. An elastic region is dry, whatever its depth.",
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
            onChange={(smooth) => onEdit(editCurve(drawing, name, { smooth }))}
          />
          <PointsTable
            pointsM={curve.points_m}
            chosen={selection?.kind === name ? selection.point : undefined}
            least={1}
            alongTheLine
            what={what}
            onChange={(points_m) => onEdit(editCurve(drawing, name, { points_m }))}
            onRemove={(point) => onEdit(removeCurvePoint(drawing, name, point))}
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

function FrameFields({ drawing, onEdit }: { drawing: DrawingAndLine; onEdit(next: DrawingAndLine): void }) {
  const { span_m: spanM, depth_m: depthM, cell_m: cellM, background } = drawing.drawing;
  const set = (changes: Partial<DrawingAndLine["drawing"]>) => onEdit(editDrawing(drawing, changes));
  return (
    <div className="inspector">
      <Group
        title="The section"
        note="Select a region on the section or in the list to edit it. The line is made on what is drawn: the mesh follows its regions, its surface and its water table."
      >
        <NumberField
          title="Where the section begins along the line"
          label="From x"
          unit="m"
          lt={spanM[1]}
          takenOnLeave
          value={spanM[0]}
          onChange={(value) => set({ span_m: [value, spanM[1]] })}
        />
        <NumberField
          title="Where the section ends along the line"
          label="To x"
          unit="m"
          gt={spanM[0]}
          takenOnLeave
          value={spanM[1]}
          onChange={(value) => set({ span_m: [spanM[0], value] })}
        />
        <NumberField title="How deep the section goes, below its highest point" label="Depth" unit="m" gt={0} takenOnLeave value={depthM} onChange={(value) => set({ depth_m: value })} />
        <NumberField
          title="Each grid cell's width: finer, the ground drawn more closely and the grid larger"
          label="Cell across"
          unit="m"
          gt={0}
          step={0.05}
          takenOnLeave
          value={cellM[0]}
          onChange={(value) => set({ cell_m: [value, cellM[1]] })}
        />
        <NumberField
          title="Each grid cell's height: finer, the ground drawn more closely and the grid larger"
          label="Cell down"
          unit="m"
          gt={0}
          step={0.05}
          takenOnLeave
          value={cellM[1]}
          onChange={(value) => set({ cell_m: [cellM[0], value] })}
        />
      </Group>
      {background && (
        <p className="note">
          Over the {background.kind} in <code>{background.path}</code>, where no region is drawn.
        </p>
      )}
    </div>
  );
}
