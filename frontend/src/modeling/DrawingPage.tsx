// The Modeling app's Drawing page: a synthetic line drawn, then made. The modeling folder's
// drawings, one open (or a new one begun, or one erased once asked on the page; saved from the
// page's head): its tools, its section, the model's frame and its panels (the ground, the line,
// SPECFEM2D and the checks), the run bar making its line (a PAC job) and the made line's records,
// a synthetic profile's. The browser holds the drawing and its history, its edit kept for the tab
// as PAC's pages keep their settings; the server samples its interfaces and paints its grid after each
// edit, and lays out its chosen shot's domain, and its mesh while shown, a moment after the last;
// what it refuses is said where its field stands (on it, or atop its tab), counted on the run bar.

import { type FormEvent, Fragment, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { API, createDrawing, type Refusal } from "../api";
import {
  AddPointIcon,
  AlertCircleIcon,
  ArrowRightIcon,
  CheckIcon,
  CircleIcon,
  ClockIcon,
  EllipseIcon,
  FolderIcon,
  HandIcon,
  InterfaceIcon,
  MeshIcon,
  OutlineIcon,
  PlusIcon,
  ReceiversIcon,
  RectangleIcon,
  RedoIcon,
  SelectIcon,
  ShotsIcon,
  SmoothIcon,
  SnapIcon,
  StopIcon,
  StraightIcon,
  PencilIcon,
  StrataIcon,
  SurfaceIcon,
  TrashIcon,
  UndoIcon,
  WaterTableIcon,
  ZoomIcon,
} from "../kit/icons";
import { AskErase, Badge, Callout, Card, Failed, Loading, NumberChecks, Page, PlotBox, Segmented, SelectField, Tabs } from "../kit/kit";
import { RunPanel, WorkersField } from "../components/RunPanel";
import { live } from "../components/jobs";
import { readStored, useStoredState, writeStored } from "../kit/stored";
import { useAddress } from "../components/address";
import { RecordsOnly } from "../plots/Gather";
import { useJson } from "../kit/useJson";
import { useAskedInTurn } from "../kit/askedInTurn";
import { holdSaid, holdTone, useRunHold } from "../components/runHold";
import { useRuns } from "../components/runs";
import { RunSelect, RunsLoading } from "../components/RunSelect";
import { type SectionChoices, SectionStartFields } from "../components/SectionStartFields";
import { api, drawingRefusalsOf, isWithin, namedIn, said, shownIn, standingRefusals, worded } from "./api";
import {
  amend,
  begin,
  type History,
  keptEdit,
  type KeptEdit,
  record,
  redo,
  removeInterfacePoint,
  removeInterface,
  removeOutlinePoint,
  removeReceiver,
  removeShape,
  removeShot,
  setInterface,
  undo,
  unsaved,
} from "./edit";
import { drawingView, drawingViews, type Shown } from "./shown";
import { hasSoil, receiverPositionsM } from "./model";
import { GroundPanel } from "./panels/Ground";
import { LinePanel } from "./panels/Line";
import { MakingPanel } from "./panels/Making";
import { checkingText, makingTimeText } from "./making";
import { useCheck } from "./useCheck";
import { ModelFields } from "./panels/Model";
import { Section, type Selection, type Tool } from "./Section";
import "./modeling.css";
import type {
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaDrawingsAndStarts as DrawingsAndStarts,
  SchemaMachine as Machine,
  SchemaMeshLines as MeshLines,
  SchemaPreview as Preview,
  SchemaListedProfile as ListedProfile,
  SchemaProfile as Profile,
  SchemaShotDomain as ShotDomain,
  SchemaSoilChoice as SoilChoice,
} from "../schema";
import { plural } from "../kit/numbers";

// The tools down the rail, in their groups: each its name, what it does (on hover, after its key)
// where its name does not say it, its key and its icon. The view's tools (the pointer, the hand,
// the zoom) bare, as on every plot: no hover.
const TOOLS: { tool: Tool; label: string; tip?: string; key: string; icon: ReactNode }[][] = [
  [
    { tool: "pan", label: "Hand", key: "h", icon: <HandIcon /> },
    { tool: "zoom", label: "Zoom", key: "z", icon: <ZoomIcon /> },
  ],
  [
    { tool: "select", label: "Select and move", key: "v", icon: <SelectIcon /> },
    { tool: "point", label: "Add points", tip: "Click to add, right-click to remove", key: "p", icon: <AddPointIcon /> },
  ],
  [
    { tool: "interface", label: "Interface", tip: "Splits a layer, drawn left to right", key: "i", icon: <InterfaceIcon /> },
    { tool: "outline", label: "Outline", tip: "Click points, Enter closes it", key: "o", icon: <OutlineIcon /> },
    { tool: "circle", label: "Circle", key: "c", icon: <CircleIcon /> },
    { tool: "ellipse", label: "Ellipse", key: "e", icon: <EllipseIcon /> },
    { tool: "rectangle", label: "Rectangle", key: "r", icon: <RectangleIcon /> },
  ],
  [
    { tool: "surface", label: "Surface", tip: "The ground's top, drawn left to right", key: "u", icon: <SurfaceIcon /> },
    { tool: "water_table", label: "Water table", tip: "Drawn left to right", key: "w", icon: <WaterTableIcon /> },
  ],
  [
    { tool: "receivers", label: "Receivers", tip: "Click to place, right-click to remove", key: "g", icon: <ReceiversIcon /> },
    { tool: "shots", label: "Shots", tip: "Click to place, right-click to remove", key: "s", icon: <ShotsIcon /> },
  ],
];

/** The view's tools, bare on the rail as on every plot. */
const VIEW_TOOLS: Tool[] = ["select", "pan", "zoom"];

type Tab = "ground" | "line" | "making";
const TABS: [Tab, string][] = [
  ["ground", "Ground"],
  ["line", "Line"],
  ["making", "SPECFEM2D"],
];

// The chosen shot's domain is asked this long after the drawing's last edit, its mesh (while
// shown) this long.
const DOMAIN_WAIT_S = 0.25;
const MESH_WAIT_S = 0.5;
// What the page keeps for the tab: where it was (its address: the drawing open), the edit made to
// it, the cores its line is made on (none chosen: the machine's default).
const PLACE_KEY = "pac.modeling.drawing.place";
const EDIT_KEY = "pac.modeling.edit@2";
const CORES_KEY = "pac.modeling.cores";

/** A drawing open: its name, its history (its present the drawing as edited) and the drawing as
 * saved. */
interface Opened {
  name: string;
  history: History<DrawingAndLine>;
  saved: DrawingAndLine;
}

export default function DrawingPage() {
  // The drawing open, in the address as each page keeps what it shows; opened from the menu, the
  // one this tab had. None open: none kept either, so that none comes back.
  const [params, update] = useAddress(PLACE_KEY);
  const name = params.get("drawing") ?? "";
  const setName = useCallback(
    (next: string) => {
      if (!next) writeStored(PLACE_KEY, null);
      update({ drawing: next || null });
    },
    [update],
  );
  const [opened, setOpened] = useState<Opened | null>(null);
  const [listed, setListed] = useState<DrawingsAndStarts | null>(null);
  // What could not be done (the drawings listed, one opened), and why.
  const [error, setError] = useState<{ title: string; reason: string } | null>(null);
  // The drawing frozen while its line is made.
  const [running, setRunning] = useState(false);
  const open = opened && opened.name === name ? opened : null;

  useEffect(() => {
    api.drawings().then(setListed, (failure) =>
      setError({ title: "The drawings could not be listed", reason: said(failure)[0] }),
    );
  }, []);
  // The drawing named, read from the server: as saved, and as the tab left it. One that cannot be
  // opened (too big, an earlier PAC's) stays chosen, said why, for its bin to erase it.
  const [unopened, setUnopened] = useState<string | null>(null);
  useEffect(() => {
    if (!name || opened?.name === name) return;
    let cancelled = false;
    api.open(name).then(
      (found) => {
        if (!cancelled) setOpened({ name, history: begin(keptEdit(readStored<KeptEdit>(EDIT_KEY), name, found)), saved: found });
      },
      (failure) => {
        if (cancelled) return;
        setError({ title: `${name} could not be opened`, reason: said(failure)[0] });
        setUnopened(name);
      },
    );
    return () => {
      cancelled = true;
    };
  }, [name, opened?.name, setName]);

  const dirty = open !== null && unsaved(open.history.present, open.saved);
  // The drawing open saved as edited, from the page's head or Ctrl+S; not while its line is made.
  const [saving, setSaving] = useState(false);
  const save = async () => {
    if (!open || !dirty || saving || running) return;
    const [saved, drawing] = [open.name, open.history.present];
    setSaving(true);
    try {
      await api.save(saved, drawing);
      setOpened((now) => (now && now.name === saved ? { ...now, saved: drawing } : now));
      setError(null);
    } catch (failure) {
      setError({ title: "The drawing was not saved", reason: said(failure, namedIn(drawing)).join(" ") });
    } finally {
      setSaving(false);
    }
  };
  // The drawing open asked to be erased: asked on the page first. Once erased, its edit kept for
  // the tab goes with it (a drawing begun later under its name starts afresh), none open after.
  const [erasing, setErasing] = useState(false);
  const erase = (drawing: string) => {
    setErasing(false);
    api.erase(drawing).then(
      () => {
        if (readStored<KeptEdit>(EDIT_KEY)?.name === drawing) writeStored(EDIT_KEY, null);
        setError(null);
        setListed((now) => now && { ...now, drawings: now.drawings.filter((one) => one !== drawing) });
        setOpened(null);
        setName("");
      },
      (failure) => setError({ title: `${drawing} was not erased`, reason: said(failure)[0] }),
    );
  };
  // The drawing asked for while the one open has changes not saved: asked on the page first. Left,
  // its changes go: read afresh when chosen again, none kept for the tab.
  const [leaving, setLeaving] = useState<string | null>(null);
  const go = (next: string) => {
    setLeaving(null);
    setErasing(false);
    setError(null);
    if (open !== null && next !== open.name) {
      setOpened(null);
      if (readStored<KeptEdit>(EDIT_KEY)?.name === open.name) writeStored(EDIT_KEY, null);
    }
    setName(next);
  };
  const choose = (next: string) => (dirty ? setLeaving(next) : go(next));
  // A drawing begun: listed, and opened unless another was chosen meanwhile (`open` false).
  const begun = (drawing: string, made: DrawingAndLine, open: boolean) => {
    setListed((now) => now && { ...now, drawings: [...now.drawings, drawing].sort() });
    if (!open) return;
    setOpened({ name: drawing, history: begin(made), saved: made });
    setName(drawing);
  };
  const change = useCallback(
    (update: (history: History<DrawingAndLine>) => History<DrawingAndLine>) =>
      setOpened((now) => now && { ...now, history: update(now.history) }),
    [],
  );
  // A line being made found back by the run bar, a drawing open or not: its drawing shown.
  const showFound = (drawing: string) => {
    if (drawing !== name) setName(drawing);
  };
  // What the page asks or says, under its toolbar as Processing's pages ask: the editor below
  // keeps its size.
  const pageMessages = [
    leaving !== null && open && (
      <Callout
        key="leaving"
        tone="warn"
        title={`${open.name} has unsaved changes`}
        action={
          <>
            <button type="button" className="secondary" onClick={() => setLeaving(null)}>
              Keep editing
            </button>
            <button type="button" className="danger" onClick={() => go(leaving)}>
              Leave without saving
            </button>
          </>
        }
      >
        Leaving drops them. Save to keep them.
      </Callout>
    ),
    erasing && name && (
      <AskErase key="erasing" title={`Erase ${name}?`} eraseLabel="Erase the drawing" onKeep={() => setErasing(false)} onErase={() => erase(name)}>
        This permanently erases the drawing, its records and its waves from data/modeling. Its runs stay in Processing.
      </AskErase>
    ),
    error && (
      <Failed key="error" title={error.title}>
        {error.reason}
      </Failed>
    ),
  ].filter(Boolean);

  return (
    <Page
      icon={<PencilIcon size={24} />}
      title="Drawing"
      subtitle="Draw a ground, place receivers and shots, make the line"
      art="drawing"
      actions={
        <>
          <SelectField
            label="Drawing"
            value={name}
            onChange={choose}
            icon={<FolderIcon size={15} />}
            disabled={running}
          >
            <option value="">New drawing…</option>
            {listed?.drawings.map((drawing) => (
              <option key={drawing} value={drawing}>
                {drawing}
              </option>
            ))}
          </SelectField>
          {open && (
            <button
              type="button"
              className="secondary"
              data-tip="Save (Ctrl+S)"
              disabled={!dirty || saving || running}
              onClick={() => void save()}
            >
              {saving ? "Saving…" : "Save"}
            </button>
          )}
          {name && (
            <button
              type="button"
              className="icon danger toolbar-icon"
              aria-label={`Erase ${name}`}
              data-tip={`Erase ${name}`}
              disabled={running}
              onClick={() => {
                setLeaving(null);
                setErasing(true);
              }}
            >
              <TrashIcon size={16} />
            </button>
          )}
        </>
      }
    >
      <div className="modeling">
        {pageMessages}
        {!name ? (
          <NewDrawing listed={listed} onBegun={begun} />
        ) : open ? (
          <Editor
            key={open.name}
            name={open.name}
            history={open.history}
            saved={open.saved}
            saving={saving}
            onHistory={change}
            onSave={() => void save()}
            onSaved={(of, drawing) => setOpened((now) => (now && now.name === of ? { ...now, saved: drawing } : now))}
            onRunning={setRunning}
            onFound={showFound}
            shownAsked={params.get("shown")}
            onShown={(next) => update({ shown: next })}
          />
        ) : unopened === name ? null : (
          <Loading what={`Opening ${name}…`} height={480} />
        )}
        {/* No drawing open (none chosen, or one opening): the run bar alone, so that a line being
            made is found, its drawing opened. */}
        {!open && <RunPanel kind="modeling" config={null} target={null} missing={["a drawing"]} onFound={(job) => showFound(job.target)} />}
      </div>
    </Page>
  );
}

/** Begin from's choice of a run's inverted section: no file's (theirs are paths in the modeling
 * folder, never from its root). */
const RUN_SECTION = "/run-section";

/** The run a drawing begins over the inverted section of, chosen as the processing pages choose one,
 * its runs listed once asked. */
function RunChoice({ folder, onChange }: { folder: string; onChange(folder: string): void }) {
  const runs = useRuns();
  return (
    <>
      <RunsLoading runs={runs} />
      <RunSelect runs={runs} folder={folder} onChange={onChange} />
    </>
  );
}

/** A new drawing: its name, and what it begins from (a blank ground, a file of the modeling folder,
 * or a run's inverted section); the server's refusal said under it. Begun once the card was left
 * (`open` false), it is listed, not opened. */
function NewDrawing({
  listed,
  onBegun,
}: {
  listed: DrawingsAndStarts | null;
  onBegun(name: string, drawing: DrawingAndLine, open: boolean): void;
}) {
  const [name, setName] = useState("");
  const [start, setStart] = useState("");
  // Over a run's inverted section: the run, its section raw or smoothed, its cells' one density.
  const [folder, setFolder] = useState("");
  const [choices, setChoices] = useState<SectionChoices>({ lateral_smoothing: true, density_kg_per_m3: Number.NaN });
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const shown = useRef(true);
  useEffect(() => {
    shown.current = true;
    return () => {
      shown.current = false;
    };
  }, []);
  const fromRun = start === RUN_SECTION;
  // Begun while no job holds the run, as Model this section is.
  const held = useRunHold(fromRun ? folder : "");
  const named = name.trim();
  const ready = named !== "" && !busy && (!fromRun || (folder !== "" && choices.density_kg_per_m3 > 0 && held === null));
  const create = (event: FormEvent) => {
    event.preventDefault();
    if (!ready) return;
    setBusy(true);
    setError(null);
    (fromRun ? createDrawing(named, null, { folder, ...choices }) : createDrawing(named, start || null)).then(
      (made) => onBegun(named, made, shown.current),
      (failure) => {
        // A refusal of the name said bare, beside its field; the others as the server says them.
        const refusals = drawingRefusalsOf(failure).map((refusal) => (isWithin(refusal, ["name"]) ? { ...refusal, place: [] } : refusal));
        setError(refusals.map((refusal) => worded(refusal)).join(" "));
        setBusy(false);
      },
    );
  };
  return (
    <Card
      title="A new drawing"
      icon={<PlusIcon size={17} />}
      hint={listed && listed.drawings.length === 0 ? <>No drawings yet. Begin one here.</> : "Kept in data/modeling"}
      className="new-drawing"
    >
      {/* Its own field's check: the page's run bar does not wait on it. */}
      <NumberChecks>
        <form onSubmit={create}>
          <label className="field">
            <span className="field-label" data-tip="Folder name, no slash or leading dot" data-tip-place="above">
              Name
            </span>
            <span className="field-control">
              {/* Its name checked by the server, refused in the page's words under the form. */}
              <input
                value={name}
                spellCheck={false}
                onChange={(event) => setName(event.target.value)}
              />
            </span>
          </label>
          <SelectField
            label="Begin from"
            value={start}
            onChange={setStart}
            hint="A line file gives the drawing and line, a grid or section file the background, a run's inverted section both."
          >
            <option value="">A blank ground</option>
            <option value={RUN_SECTION}>A run's inverted section</option>
            {listed?.starts.map((file) => (
              <option key={file} value={file}>
                {file}
              </option>
            ))}
          </SelectField>
          {fromRun && (
            <>
              <RunChoice folder={folder} onChange={setFolder} />
              {held !== null && <Callout tone={holdTone(held)}>{holdSaid(held)}</Callout>}
              <SectionStartFields choices={choices} onChange={setChoices} />
            </>
          )}
          <button type="submit" disabled={!ready}>
            {busy ? "Beginning the drawing…" : "Begin the drawing"}
          </button>
          {error && <Failed title="The drawing was not begun">{error}</Failed>}
        </form>
      </NumberChecks>
    </Card>
  );
}

interface EditorProps {
  name: string;
  history: History<DrawingAndLine>;
  saved: DrawingAndLine;
  /** Whether the drawing is being saved (from the page's head). */
  saving: boolean;
  onHistory(update: (history: History<DrawingAndLine>) => History<DrawingAndLine>): void;
  /** The drawing saved as edited (Ctrl+S). */
  onSave(): void;
  /** What was sent saved of drawing `name` (a line's making, or its Check, saves it first). */
  onSaved(name: string, drawing: DrawingAndLine): void;
  /** Whether the drawing's line is being made. */
  onRunning(running: boolean): void;
  /** A line being made found back on the page: its drawing's name, to show it. */
  onFound(drawing: string): void;
  /** The view asked (the address's; null: none). */
  shownAsked: string | null;
  onShown(shown: Shown): void;
}

function Editor({ name, history, saved, saving, onHistory, onSave, onSaved, onRunning, onFound, shownAsked, onShown }: EditorProps) {
  const drawing = history.present;
  const [tool, setTool] = useState<Tool>("select");
  const [snap, setSnap] = useState(false);
  const [smooth, setSmooth] = useState(true);
  const [selection, setSelection] = useState<Selection>(null);
  const [tab, setTab] = useState<Tab>("ground");
  const [fitted, setFitted] = useState(0);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [refusals, setRefusals] = useState<Refusal[]>([]);
  const [domain, setDomain] = useState<ShotDomain | null>(null);
  const [domainRefusals, setDomainRefusals] = useState<Refusal[]>([]);
  // Why the drawing could not be checked, said under the button until the next edit or check.
  const [checkFailure, setCheckFailure] = useState<string | null>(null);
  const [machine, setMachine] = useState<Machine | null>(null);
  // Each soil type's properties, which the Ground panel shows.
  const [soils, setSoils] = useState<SoilChoice[] | null>(null);
  // From Check's click until its making's timing is accepted (the checks asked first).
  const [checking, setChecking] = useState(false);
  // The Check: the drawing's checks and its line's making timed on the cores chosen (a PAC job).
  const checked = useCheck(name);
  // The chosen shot's mesh, while shown: SPECFEM2D's, the server's answer for the drawing it was
  // asked for (its lines, or why none).
  const [meshShown, setMeshShown] = useState(false);
  const [meshAnswer, setMeshAnswer] = useState<{ of: DrawingAndLine; mesh: MeshLines | null; refusal: string | null } | null>(
    null,
  );
  // The cores SPECFEM2D's runs take (WorkersField: the cores PAC may use at most): the ones chosen,
  // else the machine's default.
  const [chosenCores, setCores] = useStoredState<number | null>(CORES_KEY, null);
  const cores = chosenCores ?? machine?.default_workers ?? 1;
  // What a making or a Check asks: the drawing as edited, on the cores chosen.
  const request = useMemo(() => ({ name, ...drawing, workers: cores }), [name, drawing, cores]);
  const asked = useMemo(() => JSON.stringify(request), [request]);
  // The line made again: its records read afresh.
  const [made, setMade] = useState(0);
  // The drawing's line, read where one is made (listed as a synthetic profile): none asked else.
  const profiles = useJson<ListedProfile[]>(`${API}/profiles`, made);
  const lineMade = (profiles.data ?? []).some((profile) => profile.name === name && profile.record_kind === "synthetic");
  const madeLine = useJson<Profile>(lineMade ? `${API}/profiles/${encodeURIComponent(name)}` : null, made);
  // Where a made line goes next, once made now or before.
  const madeLinks = (
    <span className="run-next">
      <Link to={`/modeling/visualization?line=${encodeURIComponent(name)}`}>
        Open in Visualization <ArrowRightIcon size={13} />
      </Link>
      <Link to={`/processing/active?profile=${encodeURIComponent(name)}`}>
        Open on the Active page <ArrowRightIcon size={13} />
      </Link>
    </span>
  );
  const [recordShown, setRecordShown] = useState<string | null>(null);
  const dirty = unsaved(drawing, saved);
  const named = namedIn(drawing);
  // Only soils read the water table: its tool is offered where a layer or a shape is one. Over a
  // background, its ground stands in for the layers: no interface is drawn.
  const soilDrawn = hasSoil(drawing.drawing);
  // The view shown: the one asked where the drawing offers it, else its first.
  const view = drawingView(soilDrawn, shownAsked);
  const background = drawing.drawing.background != null;
  const offered = (id: Tool) => (id !== "water_table" || soilDrawn) && (id !== "interface" || !background);
  const notOffered = (id: Tool) =>
    id === "water_table" ? "Needs a soil layer or shape" : "A background replaces the layers";
  if (!offered(tool)) setTool("select");
  // The line's shots as sigpipe places them (the preview's; none known until it answers), and
  // whether the line has the two receivers and the shot its shots' domains wait for.
  const shotCount = preview?.shot_positions_m.length;
  const placed = receiverPositionsM(drawing.line.receivers).length >= 2 && !!shotCount;

  // The drawing as edited, kept for the tab with the drawing as saved: the page left and come back
  // to finds its edit.
  useEffect(() => writeStored(EDIT_KEY, { name, drawing, from: saved } satisfies KeptEdit), [name, drawing, saved]);

  const edit = useCallback(
    (next: DrawingAndLine, step: "new" | "same" = "new") => {
      onHistory((now) => (step === "new" ? record(now, next) : amend(now, next)));
      setCheckFailure(null);
    },
    [onHistory],
  );

  // Undo and redo let go of the selection: what it named may be gone.
  const travel = (to: History<DrawingAndLine>) => {
    onHistory(() => to);
    setSelection(null);
    setCheckFailure(null);
  };

  useEffect(() => {
    api.machine().then(setMachine, () => setMachine(null));
    api.soils().then(setSoils, () => setSoils(null));
  }, []);

  // The preview of the view shown: one asked at a time, the drawing's latest edit or view asked
  // next; the picture shown stays until it answers, a view left while asked never shown.
  const previewAsked = useMemo(() => ({ drawing, view }), [drawing, view]);
  useAskedInTurn(previewAsked, (asked, waiting) =>
    api.preview(name, asked.drawing, asked.view).then(
      (found) => {
        if ((waiting()?.view ?? asked.view) !== asked.view) return;
        setPreview(found);
        setRefusals([]);
      },
      (failure) => setRefusals(drawingRefusalsOf(failure)),
    ),
  );

  // The chosen shot's domain, asked a moment after the last edit once the line is placed, one at a
  // time; the one before shown until it answers, none where the drawing is refused (said why).
  useAskedInTurn(
    placed ? drawing : null,
    (asked) =>
      api.domain(name, asked).then(
        (found) => {
          setDomain(found);
          setDomainRefusals([]);
        },
        (failure) => {
          setDomain(null);
          setDomainRefusals(drawingRefusalsOf(failure));
        },
      ),
    DOMAIN_WAIT_S * 1_000,
  );

  // The chosen shot's mesh, while shown, asked a moment after the last edit, one at a time (Gmsh
  // meshes one at a time on the server); the one before shown until the drawing's answers.
  useAskedInTurn(
    meshShown && meshAnswer?.of !== drawing ? drawing : null,
    (asked) =>
      api.mesh(name, asked).then(
        (found) => setMeshAnswer({ of: asked, mesh: found, refusal: null }),
        (failure) => setMeshAnswer({ of: asked, mesh: null, refusal: said(failure, namedIn(asked)).join(" ") }),
      ),
    MESH_WAIT_S * 1_000,
  );
  const meshStatus = !meshShown ? null : meshAnswer?.of !== drawing ? (
    <span className="mesh-status" role="status">
      Meshing…
    </span>
  ) : meshAnswer.refusal ? (
    <span className="mesh-status refused" role="status">
      Not meshed: {meshAnswer.refusal}
    </span>
  ) : null;

  // SPECFEM2D not on this machine: the line not made, nor its making timed.
  const noSpecfem2d = machine?.specfem2d === null;
  // Check: the drawing's checks, then (with SPECFEM2D) its making timed on the cores chosen, the
  // drawing saved by the server with it.
  const check = async () => {
    setChecking(true);
    setCheckFailure(null);
    try {
      const found = await api.checks(name, drawing);
      if (await checked.start(request, found, !noSpecfem2d)) onSaved(name, drawing);
    } catch (failure) {
      setCheckFailure(said(failure, named).join(" "));
    } finally {
      setChecking(false);
    }
  };
  const timingRunning = !!checked.job && live(checked.job);
  const checkRunning = checking || timingRunning;
  // The Check's checks and the making's time in words, while the drawing and cores are those it
  // checked.
  const checks = checked.sent === asked ? checked.checks : null;
  const timed = checked.job?.state === "succeeded" && checked.sent === asked ? checked.job.making_time : null;
  const timedText = timed ? makingTimeText(timed, !!machine?.specfem2d?.mpi) : null;
  const failingChecks = checks?.filter((one) => !one.holds).length ?? 0;
  // Why the Check's timing failed (not started, lost or failed), while the drawing and cores are
  // those it was asked for.
  const timingFailure =
    checked.sent === asked ? (checked.error ?? (checked.job?.state === "failed" ? (checked.job.error ?? null) : null)) : null;

  const shotXsM = drawing.line.shots.positions_m ?? preview?.shot_positions_m ?? [];
  // What is selected removed: a point of its, or the whole (a layer goes with its interface).
  const remove = () => {
    if (selection === null || selection.kind === "layer") return;
    if (selection.kind === "interface") {
      const at = { kind: "interface", index: selection.index } as const;
      edit(selection.point !== undefined ? removeInterfacePoint(drawing, at, selection.point) : removeInterface(drawing, selection.index));
    } else if (selection.kind === "shape") {
      edit(
        selection.point !== undefined
          ? removeOutlinePoint(drawing, selection.index, selection.point)
          : removeShape(drawing, selection.index),
      );
    } else if (selection.kind === "surface" || selection.kind === "water_table") {
      const at = { kind: selection.kind };
      edit(selection.point !== undefined ? removeInterfacePoint(drawing, at, selection.point) : setInterface(drawing, selection.kind, null));
    } else if (selection.kind === "receiver") {
      edit(removeReceiver(drawing, selection.index));
    } else {
      edit(removeShot(drawing, selection.index, shotXsM));
    }
    setSelection(null);
  };

  // The keys: a tool's letter, undo and redo, save, remove, let go, fit.
  useEffect(() => {
    const key = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      if (target.closest("input, textarea, select, [contenteditable]")) return;
      const command = event.ctrlKey || event.metaKey;
      const letter = event.key.toLowerCase();
      if (command && letter === "z") travel(event.shiftKey ? redo(history) : undo(history));
      else if (command && letter === "y") travel(redo(history));
      else if (command && letter === "s") onSave();
      else if (command || event.altKey) return;
      else if (event.key === "Delete" || event.key === "Backspace") remove();
      else if (event.key === "Escape") setSelection(null);
      else if (letter === "f") setFitted((count) => count + 1);
      else if (letter === "n") setSnap((on) => !on);
      else if (letter === "m") setMeshShown((on) => !on);
      else {
        const found = TOOLS.flat().find((one) => one.key === letter);
        if (!found || !offered(found.tool)) return;
        setTool(found.tool);
      }
      event.preventDefault();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });

  // The tab closed with changes not saved: asked first (the edit is kept for the tab only).
  useEffect(() => {
    if (!dirty) return;
    const leave = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", leave);
    return () => window.removeEventListener("beforeunload", leave);
  }, [dirty]);

  const status = saving ? "Saving…" : dirty ? "Unsaved changes" : "Saved";
  // What the line waits for before it is made: SPECFEM2D, and what its checks wait for too (two
  // receivers, a shot, the soils' water table).
  const twoReceivers = receiverPositionsM(drawing.line.receivers).length >= 2;
  const waterTableMissing = soilDrawn && drawing.drawing.water_table == null;
  const checksWait = [
    ...(twoReceivers ? [] : ["two receivers"]),
    ...(shotCount === 0 ? ["a shot"] : []),
    ...(waterTableMissing ? ["a water table"] : []),
  ];
  const missing = [...(noSpecfem2d ? ["SPECFEM2D"] : []), ...checksWait];
  // What the server refuses as the drawing stands, each said where its field stands (above the
  // tabs, or in its tab) and counted on the run bar; not what the line waits for (the soils' water
  // table, its two receivers). The cells left with no ground: the last picture's, while the drawing
  // is pictured.
  const refused = standingRefusals({
    preview: refusals,
    domain: placed ? domainRefusals : [],
    empty: refusals.length === 0 && !waterTableMissing ? (preview?.empty ?? null) : null,
    twoReceivers,
  });
  const refusedIn = (where: ReturnType<typeof shownIn>) => refused.filter((refusal) => shownIn(refusal.place) === where);

  return (
    <>
      <div className="modeling-editor">
        <nav className="tool-rail" role="toolbar" aria-label="Tools" aria-orientation="vertical">
          {TOOLS.map((group, i) => (
            <Fragment key={i}>
              {i > 0 && <hr />}
              {group.map((one) => (
                <button
                  key={one.tool}
                  type="button"
                  aria-pressed={tool === one.tool}
                  aria-label={one.label}
                  data-tip={
                    VIEW_TOOLS.includes(one.tool)
                      ? undefined
                      : [`${one.label} (${one.key.toUpperCase()})`, one.tip, offered(one.tool) ? undefined : notOffered(one.tool)]
                          .filter(Boolean)
                          .join("\n")
                  }
                  data-tip-place="right"
                  aria-disabled={!offered(one.tool) || undefined}
                  onClick={() => offered(one.tool) && setTool(one.tool)}
                >
                  {one.icon}
                </button>
              ))}
            </Fragment>
          ))}
          <hr />
          <button
            type="button"
            aria-pressed={meshShown}
            aria-label="Show the mesh"
            data-tip="Show the chosen shot's mesh (M)"
            data-tip-place="right"
            onClick={() => setMeshShown(!meshShown)}
          >
            <MeshIcon />
          </button>
        </nav>

        <div className="stage">
          <PlotBox>
            <Card
              title={name}
              icon={<StrataIcon size={17} />}
              className="section-card"
              plots
              tools={null}
              aside={
                <>
                  <Segmented label="Shown" value={view} options={drawingViews(soilDrawn)} onChange={onShown} />
                  <span className="head-gap" aria-hidden="true" />
                  <span role="status">
                    <Badge tone={dirty ? "warn" : "ok"}>{status}</Badge>
                  </span>
                  <button
                    type="button"
                    className="icon ghost"
                    aria-pressed={smooth}
                    aria-label="Draw smooth"
                    data-tip="Draw interfaces smooth or straight"
                    onClick={() => setSmooth(!smooth)}
                  >
                    {smooth ? <SmoothIcon size={16} /> : <StraightIcon size={16} />}
                  </button>
                  <button
                    type="button"
                    className="icon ghost"
                    aria-pressed={snap}
                    aria-label="Snap to grid lines"
                    data-tip="Snap to the grid lines (N)"
                    onClick={() => setSnap(!snap)}
                  >
                    <SnapIcon size={16} />
                  </button>
                  <span className="head-gap" aria-hidden="true" />
                  <button
                    type="button"
                    className="icon ghost"
                    aria-label="Undo"
                    data-tip="Undo (Ctrl+Z)"
                    disabled={!history.past.length}
                    onClick={() => travel(undo(history))}
                  >
                    <UndoIcon size={16} />
                  </button>
                  <button
                    type="button"
                    className="icon ghost"
                    aria-label="Redo"
                    data-tip="Redo (Ctrl+Shift+Z)"
                    disabled={!history.future.length}
                    onClick={() => travel(redo(history))}
                  >
                    <RedoIcon size={16} />
                  </button>
                </>
              }
            >
              <Section
                drawing={drawing}
                soils={soils}
                preview={preview}
                view={view}
                domain={placed ? domain : null}
                mesh={meshShown ? (meshAnswer?.mesh ?? null) : null}
                meshStatus={meshStatus}
                tool={tool}
                snap={snap}
                smooth={smooth}
                selection={selection}
                fitted={fitted}
                onSelect={(next) => {
                  setSelection(next);
                  if (next?.kind === "receiver" || next?.kind === "shot") setTab("line");
                  else if (next) setTab("ground");
                }}
                onEdit={edit}
                onTool={setTool}
              />
            </Card>
          </PlotBox>
        </div>

        <aside className="side-panel" aria-label="The drawing's settings">
          <ModelFields drawing={drawing} refusals={refusedIn("model")} onEdit={edit} />
          <Tabs
            label="Settings"
            className="side-tabs segmented"
            value={tab}
            tabs={TABS.map(([id, label]) => ({ value: id, label }))}
            onChange={setTab}
          />
          {/* A tab's own panel, from its top. */}
          <div className="side-body" role="tabpanel" key={tab}>
            {tab === "ground" && (
              <GroundPanel
                drawing={drawing}
                preview={preview}
                selection={selection}
                refusals={refusedIn("ground")}
                soils={soils}
                onSelect={setSelection}
                onEdit={edit}
                onTool={setTool}
              />
            )}
            {tab === "line" && (
              <LinePanel
                name={name}
                drawing={drawing}
                preview={preview}
                selection={selection}
                refusals={refusedIn("line")}
                onSelect={setSelection}
                onEdit={edit}
              />
            )}
            {tab === "making" && (
              <MakingPanel
                drawing={drawing}
                preview={preview}
                machine={machine}
                checks={checks}
                checkFailure={checkFailure}
                timingFailure={timingFailure}
                refusals={refusedIn("making")}
                onEdit={edit}
              />
            )}
          </div>
        </aside>
      </div>

      <RunPanel
        config={request}
        kind="modeling"
        target={name}
        missing={missing}
        refused={{
          count: refused.length,
          // The first refused said in another tab: that tab opened.
          show: () => {
            const where = refused.length > 0 ? shownIn(refused[0].place) : "model";
            if (where !== "model") setTab(where);
          },
        }}
        whole={{
          stop: "The previous line stays as it was",
          stopped: "the previous line is kept",
        }}
        // What was sent is saved: the server saves the drawing before it makes its line.
        onStarted={() => onSaved(name, drawing)}
        onRunning={onRunning}
        onFound={(job) => onFound(job.target)}
        // A making ended: its runs kept, the Check's time no longer holds.
        onDone={(job) => {
          if (job.state === "succeeded") setMade((count) => count + 1);
          checked.drop();
        }}
        summary={
          <>
            {shotCount !== undefined && (
              <span>
                <b>{plural(shotCount, "shot")}</b> to make, with their waves
              </span>
            )}
            <WorkersField
              workers={cores}
              setWorkers={setCores}
              unit="cores"
              tip={
                machine?.specfem2d?.mpi
                  ? "Cores for SPECFEM2D: a run each, the last runs split over them"
                  : "Runs at once, a core each (no MPI)"
              }
            />
            {timedText ? (
              <span className="making-time" data-tip={timedText.tip}>
                <ClockIcon size={14} />
                {timedText.said}
              </span>
            ) : (
              checks &&
              noSpecfem2d && (
                <span className="making-time" data-tip="SPECFEM2D times the making">
                  <ClockIcon size={14} />
                  Not timed
                </span>
              )
            )}
          </>
        }
        actions={(bar) => (
          <>
            {!checkRunning && failingChecks > 0 && (
              <button type="button" className="run-issue" onClick={() => setTab("making")} data-tip="Go to the checks">
                <AlertCircleIcon size={14} />
                {plural(failingChecks, "check")} {failingChecks === 1 ? "fails" : "fail"}
              </button>
            )}
            {!checkRunning && (checkFailure !== null || timingFailure) && (
              <button type="button" className="run-issue wrong" onClick={() => setTab("making")} data-tip="Go to why">
                <AlertCircleIcon size={14} />
                Check failed
              </button>
            )}
            {timingRunning && (
              <button
                type="button"
                className="secondary large"
                onClick={checked.stop}
                disabled={!!checked.job?.stopping}
                data-tip="Stop the check"
              >
                {checked.job?.stopping ? (
                  <>
                    <span className="spinner" /> Stopping…
                  </>
                ) : (
                  <>
                    <StopIcon size={14} /> Stop
                  </>
                )}
              </button>
            )}
            <button
              type="button"
              className="secondary large"
              onClick={() => void check()}
              disabled={checkRunning || bar.running || bar.wrong || checksWait.length > 0}
              data-tip={
                checked.job?.state === "queued"
                  ? "Queued behind the running job"
                  : noSpecfem2d
                    ? "Run the checks (SPECFEM2D times the making)"
                    : "Run the checks and time the making on these cores"
              }
            >
              {checkRunning ? (
                <>
                  <span className="spinner" /> {checkingText(checked.job)}
                </>
              ) : (
                <>
                  <ClockIcon size={15} /> Check
                </>
              )}
            </button>
          </>
        )}
        after={() => madeLinks}
        made={
          madeLine.data && (
            <>
              <span className="run-ok">
                <CheckIcon size={15} />
                Line made
              </span>
              {madeLinks}
            </>
          )
        }
      />

      {madeLine.data && (
        <section className="made-line" aria-label="The made line's records">
          <h2>The made line</h2>
          <RecordsOnly key={made} profile={name} file={recordShown} onFile={setRecordShown} kind="shot" />
        </section>
      )}
    </>
  );
}
