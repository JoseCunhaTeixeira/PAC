// The Modeling app's Computing page: a synthetic line drawn, then made. The modeling folder's
// drawings, one open (or a new one begun, or one erased once asked on the page; saved from the
// page's head): its tools, its section, the model's frame and its panels (the ground, the line,
// SPECFEM2D and the checks), the run bar making its line (a PAC job) and the made line's records,
// a synthetic profile's. The browser holds the drawing and its history, its edit kept for the tab
// as PAC's pages keep their settings; the server samples its interfaces and paints its grid after each
// edit, and lays out its chosen shot's domain, and its mesh while shown, a moment after the last.

import { type FormEvent, Fragment, type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { API } from "../api";
import {
  AddPointIcon,
  ArrowRightIcon,
  CircleIcon,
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
  StraightIcon,
  StrataIcon,
  SurfaceIcon,
  TrashIcon,
  UndoIcon,
  WaterTableIcon,
  ZoomIcon,
} from "../kit/icons";
import { Badge, Callout, Card, Failed, Loading, Page, PlotBox, SelectField, Tabs } from "../kit/kit";
import { RunPanel, WorkersField } from "../components/RunPanel";
import { readStored, useStoredState, writeStored } from "../kit/stored";
import { RecordsOnly } from "../plots/Gather";
import { useJson } from "../kit/useJson";
import { api, type Named, type Refusal, refusalsOf, said, worded } from "./api";
import {
  amend,
  begin,
  type History,
  record,
  redo,
  removeInterfacePoint,
  removeInterface,
  removeOutlinePoint,
  removeReceiver,
  removeShape,
  removeShot,
  setInterface,
  spunWhereAllowed,
  undo,
  unsaved,
} from "./edit";
import { hasSoil, MODEL_FIELDS, receiverPositionsM } from "./model";
import { GroundPanel } from "./panels/Ground";
import { LinePanel } from "./panels/Line";
import { MakingPanel } from "./panels/Making";
import { ModelFields } from "./panels/Model";
import { Section, type Selection, type Tool } from "./Section";
import "./modeling.css";
import type {
  SchemaCheck as Check,
  SchemaDrawing as Drawing,
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaDrawingsAndStarts as DrawingsAndStarts,
  SchemaMachine as Machine,
  SchemaMeshLines as MeshLines,
  SchemaPreview as Preview,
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

// The chosen shot's domain is asked this long after the drawing's last edit (whether its ground
// is the same all along the line this long after the ground's), its mesh (while shown) this long.
const DOMAIN_WAIT_S = 0.25;
const MESH_WAIT_S = 0.5;
// What the page keeps for the tab: the drawing open, the edit made to it, the workers.
const DRAWING_KEY = "pac.modeling.drawing";
const EDIT_KEY = "pac.modeling.edit@2";
const WORKERS_KEY = "pac.modeling.workers";
// A drawing's name, a folder's own (as the server's): no separator, not starting with a dot.
const NAME_PATTERN = String.raw`[^\/\\.][^\/\\]*`;

/** A drawing's layers and shapes, by which a refusal names them. */
const namedIn = (drawing: DrawingAndLine): Named => ({ layers: drawing.drawing.layers, shapes: drawing.drawing.shapes });

/** A drawing open: its name, its history (its present the drawing as edited) and the drawing as
 * saved. */
interface Opened {
  name: string;
  history: History<DrawingAndLine>;
  saved: DrawingAndLine;
}

/** The drawing `found` (the server's, as saved) as the tab last left it: its edit kept, where it
 * edited this one's ground or line (a shot chosen alone is no edit). */
function keptEdit(name: string, found: DrawingAndLine): DrawingAndLine {
  const kept = readStored<{ name: string; drawing: DrawingAndLine }>(EDIT_KEY);
  const edited = (drawing: DrawingAndLine) => JSON.stringify([drawing.drawing, drawing.line]);
  return kept && kept.name === name && edited(kept.drawing) !== edited(found) ? kept.drawing : found;
}

export default function ComputingPage() {
  const [name, setName] = useStoredState(DRAWING_KEY, "");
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
  // The drawing named, read from the server: as saved, and as the tab left it.
  useEffect(() => {
    if (!name || opened?.name === name) return;
    let cancelled = false;
    api.open(name).then(
      (found) => {
        if (!cancelled) setOpened({ name, history: begin(keptEdit(name, found)), saved: found });
      },
      (failure) => {
        if (cancelled) return;
        setError({ title: `${name} could not be opened`, reason: said(failure)[0] });
        setName("");
      },
    );
    return () => {
      cancelled = true;
    };
  }, [name, opened?.name, setName]);

  const dirty = open !== null && unsaved(open.history.present, open.saved);
  // The drawing open saved as edited, from the page's head.
  const [saving, setSaving] = useState(false);
  const save = async () => {
    if (!open || !dirty || saving) return;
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
        if (readStored<{ name: string }>(EDIT_KEY)?.name === drawing) writeStored(EDIT_KEY, null);
        setError(null);
        setListed((now) => now && { ...now, drawings: now.drawings.filter((one) => one !== drawing) });
        setOpened(null);
        setName("");
      },
      (failure) => setError({ title: `${drawing} was not erased`, reason: said(failure)[0] }),
    );
  };
  // The drawing asked for while the one open has changes not saved: asked on the page first.
  const [leaving, setLeaving] = useState<string | null>(null);
  const go = (next: string) => {
    setLeaving(null);
    setErasing(false);
    setError(null);
    setName(next);
  };
  const choose = (next: string) => (dirty ? setLeaving(next) : go(next));
  const begun = (drawing: string, made: DrawingAndLine) => {
    setOpened({ name: drawing, history: begin(made), saved: made });
    setListed((now) => now && { ...now, drawings: [...now.drawings, drawing].sort() });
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
  // What the page asks or says: over the section while a drawing is open, which keeps its size;
  // on the page while none is.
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
      <Callout
        key="erasing"
        tone="warn"
        title={`Erase ${name}?`}
        action={
          <>
            <button type="button" className="secondary" onClick={() => setErasing(false)}>
              Keep it
            </button>
            <button type="button" className="danger" onClick={() => erase(name)}>
              Erase the drawing
            </button>
          </>
        }
      >
        This permanently erases the drawing, its records and its waves from data/modeling. Its runs stay in Processing.
      </Callout>
    ),
    error && (
      <Failed key="error" title={error.title}>
        {error.reason}
      </Failed>
    ),
  ].filter(Boolean);

  return (
    <Page
      icon={<StrataIcon size={24} />}
      title="Computing"
      subtitle="Draw a ground, place receivers and shots, make the line"
      art="modeling"
      actions={
        <>
          <SelectField
            label="Drawing"
            title="The drawing being edited"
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
        {!open && pageMessages}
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
            onSaved={(drawing) => setOpened((now) => now && { ...now, saved: drawing })}
            onRunning={setRunning}
            onFound={showFound}
            messages={pageMessages}
          />
        ) : (
          <Loading what={`Opening ${name}…`} height={480} />
        )}
        {/* No drawing open (none chosen, or one opening): the run bar alone, so that a line being
            made is found, its drawing opened. */}
        {!open && <RunPanel kind="modeling" config={null} target={null} missing={["a drawing"]} onFound={(job) => showFound(job.target)} />}
      </div>
    </Page>
  );
}

/** A new drawing: its name, and what it begins from (a blank ground, or a file of the modeling
 * folder); the server's refusal said under it. */
function NewDrawing({ listed, onBegun }: { listed: DrawingsAndStarts | null; onBegun(name: string, drawing: DrawingAndLine): void }) {
  const [name, setName] = useState("");
  const [start, setStart] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const create = (event: FormEvent) => {
    event.preventDefault();
    const named = name.trim();
    setBusy(true);
    api.create(named, start || null).then(
      (made) => onBegun(named, made),
      (failure) => {
        setError(said(failure).join(" "));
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
      <form onSubmit={create}>
        <label className="field">
          <span className="field-label" data-tip="Folder name, no slash or leading dot" data-tip-place="above">
            Name
          </span>
          <span className="field-control">
            <input
              value={name}
              required
              pattern={NAME_PATTERN}
              spellCheck={false}
              onChange={(event) => setName(event.target.value)}
            />
          </span>
        </label>
        <SelectField
          label="Begin from"
              title="Blank, or a file in data/modeling"
          value={start}
          onChange={setStart}
          hint="A line file gives the drawing and line. A grid or section gives the background."
        >
          <option value="">A blank ground</option>
          {listed?.starts.map((file) => (
            <option key={file} value={file}>
              {file}
            </option>
          ))}
        </SelectField>
        <button type="submit" disabled={busy || !name.trim()}>
          Begin the drawing
        </button>
        {error && <Failed title="The drawing was not begun">{error}</Failed>}
      </form>
    </Card>
  );
}

interface EditorProps {
  name: string;
  /** What the page asks or says (leaving the drawing with changes, erasing it, what failed). */
  messages: ReactNode[];
  history: History<DrawingAndLine>;
  saved: DrawingAndLine;
  /** Whether the drawing is being saved (from the page's head). */
  saving: boolean;
  onHistory(update: (history: History<DrawingAndLine>) => History<DrawingAndLine>): void;
  /** The drawing saved as edited (Ctrl+S). */
  onSave(): void;
  /** What was sent saved (a line's making saves its drawing first). */
  onSaved(drawing: DrawingAndLine): void;
  /** Whether the drawing's line is being made. */
  onRunning(running: boolean): void;
  /** A line being made found back on the page: its drawing's name, to show it. */
  onFound(drawing: string): void;
}

function Editor({ name, messages, history, saved, saving, onHistory, onSave, onSaved, onRunning, onFound }: EditorProps) {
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
  // Whether the ground `of` is the same all along the line (sigpipe's unchanged; null, not
  // known): the server's last answer.
  const [alongAnswer, setAlongAnswer] = useState<{ of: Drawing; same: boolean | null } | null>(null);
  // What could not be done (the drawing saved, checked), and why.
  const [notice, setNotice] = useState<{ title: string; reason: string } | null>(null);
  const [machine, setMachine] = useState<Machine | null>(null);
  // Each soil type's properties, which the Ground panel shows.
  const [soils, setSoils] = useState<SoilChoice[] | null>(null);
  const [checks, setChecks] = useState<Check[] | null>(null);
  const [checking, setChecking] = useState(false);
  // The chosen shot's mesh, while shown: SPECFEM2D's, the server's answer for the drawing it was
  // asked for (its lines, or why none).
  const [meshShown, setMeshShown] = useState(false);
  const [meshAnswer, setMeshAnswer] = useState<{ of: DrawingAndLine; mesh: MeshLines | null; refusal: string | null } | null>(
    null,
  );
  // SPECFEM2D's runs at once, a core each (WorkersField: the machine's cores at most).
  const [workers, setWorkers] = useStoredState(WORKERS_KEY, 1);
  // The line made again: its records read afresh.
  const [made, setMade] = useState(0);
  const madeLine = useJson<Profile>(`${API}/profiles/${encodeURIComponent(name)}`, made);
  const [recordShown, setRecordShown] = useState<string | null>(null);
  const dirty = unsaved(drawing, saved);
  const named = namedIn(drawing);
  // Only soils read the water table: its tool is offered where a layer or a shape is one. Over a
  // background, its ground stands in for the layers: no interface is drawn.
  const soilDrawn = hasSoil(drawing.drawing);
  const background = drawing.drawing.background != null;
  const offered = (id: Tool) => (id !== "water_table" || soilDrawn) && (id !== "interface" || !background);
  const notOffered = (id: Tool) =>
    id === "water_table" ? "Needs a soil layer or shape" : "A background replaces the layers";
  if (!offered(tool)) setTool("select");
  // The line's shots as sigpipe places them (the preview's; none known until it answers), and
  // whether the line has the two receivers and the shot its shots' domains wait for.
  const shotCount = preview?.shot_positions_m.length;
  const placed = receiverPositionsM(drawing.line.receivers).length >= 2 && !!shotCount;
  // Whether the line's runs are asked of the server: in plane strain always; spun about its shots
  // once it said whether its ground changes along the line (the line then back in plane strain;
  // spun again by its file, refused, said why).
  const ground = drawing.drawing;
  const runnable = drawing.line.specfem2d.geometry !== "axisymmetric" || alongAnswer?.of === ground;

  // The drawing as edited, kept for the tab: the page left and come back to finds it.
  useEffect(() => writeStored(EDIT_KEY, { name, drawing }), [name, drawing]);

  const edit = useCallback(
    (next: DrawingAndLine, step: "new" | "same" = "new") => {
      onHistory((now) => (step === "new" ? record(now, next) : amend(now, next)));
      setChecks(null);
    },
    [onHistory],
  );

  // Undo and redo let go of the selection: what it named may be gone.
  const travel = (to: History<DrawingAndLine>) => {
    onHistory(() => to);
    setSelection(null);
    setChecks(null);
  };

  useEffect(() => {
    api.machine().then(setMachine, () => setMachine(null));
    api.soils().then(setSoils, () => setSoils(null));
  }, []);

  // The preview: one asked at a time, the drawing's latest edit asked next.
  const asked = useRef<DrawingAndLine | null>(null);
  const busy = useRef(false);
  useEffect(() => {
    asked.current = drawing;
    if (busy.current) return; // one in flight: this drawing asked once it answers
    busy.current = true;
    void (async () => {
      for (let next = asked.current; next !== null; next = asked.current) {
        asked.current = null;
        try {
          const found = await api.preview(name, next);
          setPreview(found);
          setRefusals([]);
        } catch (failure) {
          setRefusals(refusalsOf(failure));
        }
      }
      busy.current = false;
    })();
  }, [name, drawing]);

  // Whether the ground is the same all along the line, asked a moment after its last edit (the
  // answer before kept until then); not known where the server refuses it. A line spun about its
  // shots on a ground found to change along it: back in plane strain, in the step of the edit
  // that changed it (undone with it).
  useEffect(() => {
    if (alongAnswer?.of === ground) return;
    let current = true;
    const timer = window.setTimeout(() => {
      api.sameAllAlong(name, ground).then(
        (same) => {
          if (!current) return;
          setAlongAnswer({ of: ground, same });
          if (same) return;
          onHistory((now) => {
            if (now.present.drawing !== ground) return now;
            const allowed = spunWhereAllowed(now.present, false);
            return allowed === now.present ? now : amend(now, allowed);
          });
        },
        () => current && setAlongAnswer({ of: ground, same: null }),
      );
    }, DOMAIN_WAIT_S * 1_000);
    return () => {
      current = false;
      window.clearTimeout(timer);
    };
  }, [name, ground, alongAnswer, onHistory]);

  // The chosen shot's domain, asked a moment after the last edit once the line is placed (and
  // runnable); the one before shown until it answers, none where the drawing is refused (said
  // why).
  useEffect(() => {
    if (!placed || !runnable) return;
    let current = true;
    const timer = window.setTimeout(() => {
      api.domain(name, drawing).then(
        (found) => {
          if (!current) return;
          setDomain(found);
          setDomainRefusals([]);
        },
        (failure) => {
          if (!current) return;
          setDomain(null);
          setDomainRefusals(refusalsOf(failure));
        },
      );
    }, DOMAIN_WAIT_S * 1_000);
    return () => {
      current = false;
      window.clearTimeout(timer);
    };
  }, [name, drawing, placed, runnable]);

  // The chosen shot's mesh, while shown, asked a moment after the last edit (an answer for an
  // earlier drawing dropped); the one before shown until it answers.
  useEffect(() => {
    if (!meshShown || meshAnswer?.of === drawing || !runnable) return;
    let current = true;
    const timer = window.setTimeout(() => {
      api.mesh(name, drawing).then(
        (found) => current && setMeshAnswer({ of: drawing, mesh: found, refusal: null }),
        (failure) => current && setMeshAnswer({ of: drawing, mesh: null, refusal: said(failure, namedIn(drawing)).join(" ") }),
      );
    }, MESH_WAIT_S * 1_000);
    return () => {
      current = false;
      window.clearTimeout(timer);
    };
  }, [meshShown, meshAnswer, name, drawing, runnable]);
  const meshStatus = !meshShown ? null : meshAnswer?.of !== drawing ? (
    <span className="mesh-status" role="status">
      Meshing…
    </span>
  ) : meshAnswer.refusal ? (
    <span className="mesh-status refused" role="status">
      Not meshed: {meshAnswer.refusal}
    </span>
  ) : null;

  const check = async () => {
    setChecking(true);
    try {
      setChecks(await api.checks(name, drawing));
    } catch (failure) {
      setNotice({ title: "The drawing could not be checked", reason: said(failure, named).join(" ") });
    } finally {
      setChecking(false);
    }
  };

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

  // Each said once: the domain's route refuses what the preview's does; the model's own fields'
  // under them.
  const ofTheModel = ({ place }: Refusal) =>
    place[0] === "drawing" && (MODEL_FIELDS as readonly unknown[]).includes(place[1]);
  const problems = [
    ...new Set([
      ...[...refusals, ...(placed ? domainRefusals : [])]
        .filter((refusal) => !ofTheModel(refusal))
        .map((refusal) => worded(refusal, named)),
      ...(preview?.empty ? [preview.empty] : []),
    ]),
  ];
  // Over the section: what the page asks or says, what could not be checked, what the line waits
  // on.
  const shown = [
    ...messages,
    notice && (
      <Failed
        key="notice"
        title={notice.title}
        action={
          <button type="button" className="ghost" onClick={() => setNotice(null)}>
            Dismiss
          </button>
        }
      >
        {notice.reason}
      </Failed>
    ),
    ...problems.map((problem) => (
      <Callout key={problem} tone="warn">
        {problem}
      </Callout>
    )),
  ].filter(Boolean);
  const status = saving ? "Saving…" : dirty ? "Unsaved changes" : "Saved";
  // What the line waits for before it is made: SPECFEM2D, two receivers, a shot, the soils' water
  // table.
  const missing = [
    ...(machine && machine.specfem2d === null ? ["SPECFEM2D"] : []),
    ...(receiverPositionsM(drawing.line.receivers).length < 2 ? ["two receivers"] : []),
    ...(shotCount === 0 ? ["a shot"] : []),
    ...(soilDrawn && drawing.drawing.water_table == null ? ["a water table"] : []),
  ];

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
                domain={placed ? domain : null}
                mesh={meshShown ? (meshAnswer?.mesh ?? null) : null}
                meshStatus={meshStatus}
                messages={shown.length > 0 ? shown : undefined}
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
          <ModelFields drawing={drawing} refusals={refusals} onEdit={edit} />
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
                refusals={refusals}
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
                refusals={refusals}
                onSelect={setSelection}
                onEdit={edit}
              />
            )}
            {tab === "making" && (
              <MakingPanel
                drawing={drawing}
                sameAllAlong={alongAnswer?.same !== false}
                preview={preview}
                machine={machine}
                checks={checks}
                checking={checking}
                refusals={refusals}
                onEdit={edit}
                onCheck={() => void check()}
              />
            )}
          </div>
        </aside>
      </div>

      <RunPanel
        config={{ name, ...drawing, workers }}
        kind="modeling"
        target={name}
        missing={missing}
        whole={{
          stop: "The previous line stays as it was",
          stopped: "the previous line is kept",
        }}
        // What was sent is saved: the server saves the drawing before it makes its line.
        onStarted={() => onSaved(drawing)}
        onRunning={onRunning}
        onFound={(job) => onFound(job.target)}
        onDone={(job) => {
          if (job.state === "succeeded") setMade((count) => count + 1);
        }}
        summary={
          <>
            {shotCount !== undefined && (
              <span>
                <b>{plural(shotCount, "shot")}</b> to make, with their waves
              </span>
            )}
            <WorkersField workers={workers} setWorkers={setWorkers} tip="Parallel SPECFEM2D runs, one core each" />
          </>
        }
        after={() => (
          <span className="run-next">
            <Link to={`/modeling/visualization?line=${encodeURIComponent(name)}`}>
              Open in Visualization <ArrowRightIcon size={13} />
            </Link>
            <Link to={`/active?profile=${encodeURIComponent(name)}`}>
              Open on the Active page <ArrowRightIcon size={13} />
            </Link>
          </span>
        )}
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
