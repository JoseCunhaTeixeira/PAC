// The Modeling app's Computing page: a synthetic line drawn, then made. The modeling folder's
// drawings, one open (or a new one begun, or one erased once asked on the page): its tools, its section, its panels (the ground, the
// line, SPECFEM2D and the checks), the run bar making its line (a PAC job) and the made line's
// records, a synthetic profile's. The browser holds the drawing and its history, its edit kept for the tab as PAC's
// pages keep their settings; the server samples its curves and paints its grid after each edit,
// and lays out its chosen shot's domain a moment after the last.

import { type FormEvent, type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { API } from "../api";
import { COLOR_MAPS } from "../plots/colormaps";
import {
  AddPointIcon,
  ArrowRightIcon,
  CircleIcon,
  EllipseIcon,
  FitIcon,
  FolderIcon,
  InterfaceIcon,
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
} from "../kit/icons";
import { Badge, Callout, Card, Failed, Loading, Page, SelectField, Tabs } from "../kit/kit";
import { RunPanel, WorkersField } from "../components/RunPanel";
import { readStored, useStoredState, writeStored } from "../kit/stored";
import { RecordsOnly } from "../plots/Gather";
import { useJson } from "../kit/useJson";
import { api, type Refusal, refusalsOf, said, worded } from "./api";
import { colored } from "./colors";
import {
  amend,
  begin,
  type History,
  record,
  redo,
  removeCurvePoint,
  removePoint,
  removeReceiver,
  removeRegion,
  removeShot,
  setCurve,
  undo,
} from "./edit";
import { hasSoil, shotDepthsM } from "./model";
import { GroundPanel } from "./panels/Ground";
import { LinePanel } from "./panels/Line";
import { MakingPanel } from "./panels/Making";
import { Section, type Selection, type Tool } from "./Section";
import "./modeling.css";
import type {
  SchemaCheck as Check,
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaDrawingsAndStarts as DrawingsAndStarts,
  SchemaMachine as Machine,
  SchemaPreview as Preview,
  SchemaProfile as Profile,
  SchemaShotDomain as ShotDomain,
  SchemaSoilChoice as SoilChoice,
} from "../schema";
import { plural } from "../kit/numbers";

const TOOLS: { tool: Tool; label: string; key: string; icon: ReactNode }[] = [
  { tool: "select", label: "Select and move", key: "v", icon: <SelectIcon /> },
  { tool: "point", label: "Add points", key: "p", icon: <AddPointIcon /> },
  { tool: "layer", label: "Layer", key: "l", icon: <InterfaceIcon /> },
  { tool: "body", label: "Outline", key: "o", icon: <OutlineIcon /> },
  { tool: "circle", label: "Circle", key: "c", icon: <CircleIcon /> },
  { tool: "ellipse", label: "Ellipse", key: "e", icon: <EllipseIcon /> },
  { tool: "rectangle", label: "Rectangle", key: "r", icon: <RectangleIcon /> },
  { tool: "surface", label: "Surface", key: "u", icon: <SurfaceIcon /> },
  { tool: "water_table", label: "Water table", key: "w", icon: <WaterTableIcon /> },
  { tool: "receivers", label: "Receivers", key: "g", icon: <ReceiversIcon /> },
  { tool: "shots", label: "Shots", key: "s", icon: <ShotsIcon /> },
];

type Tab = "ground" | "line" | "making";
const TABS: [Tab, string][] = [
  ["ground", "Ground"],
  ["line", "Line"],
  ["making", "SPECFEM2D"],
];

// The chosen shot's domain is asked this long after the drawing's last edit.
const DOMAIN_WAIT_S = 0.25;
// What the page keeps for the tab: the drawing open, the edit made to it, the workers.
const DRAWING_KEY = "pac.modeling.drawing";
const EDIT_KEY = "pac.modeling.edit";
const WORKERS_KEY = "pac.modeling.workers";
// A drawing's name, a folder's own (as the server's): no separator, not starting with a dot.
const NAME_PATTERN = String.raw`[^\/\\.][^\/\\]*`;
// The run bar's words, a drawing open or not.
/** A drawing open: its name, its history (its present the drawing as edited) and the drawing as
 * saved. */
interface Opened {
  name: string;
  history: History<DrawingAndLine>;
  saved: DrawingAndLine;
}

/** The drawing `found` (the server's, as saved) as the tab last left it: its edit kept, where it
 * edited this one. */
function keptEdit(name: string, found: DrawingAndLine): DrawingAndLine {
  const kept = readStored<{ name: string; drawing: DrawingAndLine }>(EDIT_KEY);
  return kept && kept.name === name && JSON.stringify(kept.drawing) !== JSON.stringify(found) ? kept.drawing : found;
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

  const dirty = open !== null && open.history.present !== open.saved;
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

  return (
    <Page
      icon={<StrataIcon size={24} />}
      title="Computing"
      subtitle="Draw a ground, place its receivers and shots, and make its line with SPECFEM2D"
      art="modeling"
      actions={
        <>
          <SelectField
            label="Drawing"
            title="The drawing shown and edited, kept in data/modeling"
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
          {name && (
            <button
              type="button"
              className="icon danger toolbar-icon"
              aria-label={`Erase ${name}`}
              data-tip={`Erase ${name}\nIts line's records and its shots' waves go with it; its runs stay in Processing`}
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
        {leaving !== null && open && (
          <Callout
            tone="warn"
            title={`${open.name} has changes not saved`}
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
            Leaving drops them; Save keeps them.
          </Callout>
        )}
        {erasing && name && (
          <Callout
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
            The drawing, its line's records and its shots' waves leave data/modeling for good. Its runs
            stay in Processing, where Visualization erases each.
          </Callout>
        )}
        {error && <Failed title={error.title}>{error.reason}</Failed>}
        {!name ? (
          <NewDrawing listed={listed} onBegun={begun} />
        ) : open ? (
          <Editor
            key={open.name}
            name={open.name}
            history={open.history}
            saved={open.saved}
            onHistory={change}
            onSaved={(drawing) => setOpened((now) => now && { ...now, saved: drawing })}
            onRunning={setRunning}
            onFound={showFound}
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
      hint={listed && listed.drawings.length === 0 ? <>None yet: begin one here.</> : "Kept in data/modeling"}
      className="new-drawing"
    >
      <form onSubmit={create}>
        <label className="field">
          <span className="field-label" data-tip="A folder's name: no slash, not starting with a dot" data-tip-place="above">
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
              title="What the new drawing begins with: nothing, or one of data/modeling's files"
          value={start}
          onChange={setStart}
          hint="A line's file brings its drawing or layers, and its line; a grid or a section goes under the drawing."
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
  history: History<DrawingAndLine>;
  saved: DrawingAndLine;
  onHistory(update: (history: History<DrawingAndLine>) => History<DrawingAndLine>): void;
  onSaved(drawing: DrawingAndLine): void;
  /** Whether the drawing's line is being made. */
  onRunning(running: boolean): void;
  /** A line being made found back on the page: its drawing's name, to show it. */
  onFound(drawing: string): void;
}

function Editor({ name, history, saved, onHistory, onSaved, onRunning, onFound }: EditorProps) {
  const drawing = history.present;
  const [tool, setTool] = useState<Tool>("select");
  const [snap, setSnap] = useState(false);
  const [smooth, setSmooth] = useState(true);
  const [selection, setSelection] = useState<Selection>(null);
  const [tab, setTab] = useState<Tab>("ground");
  const [fitted, setFitted] = useState(0);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [picture, setPicture] = useState<string | null>(null);
  const [refusals, setRefusals] = useState<Refusal[]>([]);
  const [domain, setDomain] = useState<ShotDomain | null>(null);
  const [domainRefusal, setDomainRefusal] = useState<string[]>([]);
  // What could not be done (the drawing saved, checked), and why.
  const [notice, setNotice] = useState<{ title: string; reason: string } | null>(null);
  const [machine, setMachine] = useState<Machine | null>(null);
  // Each soil type's properties, which the Ground panel shows.
  const [soils, setSoils] = useState<SoilChoice[] | null>(null);
  const [checks, setChecks] = useState<Check[] | null>(null);
  const [checking, setChecking] = useState(false);
  const [saving, setSaving] = useState(false);
  // SPECFEM2D's runs at once, a core each (WorkersField: the machine's cores at most).
  const [workers, setWorkers] = useStoredState(WORKERS_KEY, 1);
  // The line made again: its records read afresh.
  const [made, setMade] = useState(0);
  const madeLine = useJson<Profile>(`${API}/profiles/${encodeURIComponent(name)}`, made);
  const [recordShown, setRecordShown] = useState<string | null>(null);
  const dirty = drawing !== saved;
  const names = drawing.drawing.regions.map((region) => region.name);
  // Only soils read the water table: its tool is offered where a region is one.
  const soilDrawn = hasSoil(drawing.drawing);
  const offered = (id: Tool) => id !== "water_table" || soilDrawn;
  if (!offered(tool)) setTool("select");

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
          const painted = await colored(found.shear_velocity_picture.png, COLOR_MAPS.shear_velocity);
          setPreview(found);
          setPicture(painted);
          setRefusals([]);
        } catch (failure) {
          setRefusals(refusalsOf(failure));
        }
      }
      busy.current = false;
    })();
  }, [name, drawing]);

  // The chosen shot's domain, asked a moment after the last edit; the one before shown until it
  // answers, none where the drawing is refused (said why).
  useEffect(() => {
    let current = true;
    const timer = window.setTimeout(() => {
      api.domain(name, drawing).then(
        (found) => {
          if (!current) return;
          setDomain(found);
          setDomainRefusal([]);
        },
        (failure) => {
          if (!current) return;
          setDomain(null);
          setDomainRefusal(
            said(
              failure,
              drawing.drawing.regions.map((region) => region.name),
            ),
          );
        },
      );
    }, DOMAIN_WAIT_S * 1_000);
    return () => {
      current = false;
      window.clearTimeout(timer);
    };
  }, [name, drawing]);

  const save = useCallback(async () => {
    setSaving(true);
    try {
      await api.save(name, drawing);
      onSaved(drawing);
      setNotice(null);
    } catch (failure) {
      setNotice({ title: "The drawing was not saved", reason: said(failure, names).join(" ") });
    } finally {
      setSaving(false);
    }
  }, [name, drawing, names, onSaved]);

  const check = async () => {
    setChecking(true);
    try {
      setChecks(await api.checks(name, drawing));
    } catch (failure) {
      setNotice({ title: "The drawing could not be checked", reason: said(failure, names).join(" ") });
    } finally {
      setChecking(false);
    }
  };

  const shotXsM = drawing.line.shots.positions_m ?? preview?.shot_positions_m ?? [];
  const shotZsM = shotDepthsM(drawing.line.shots, shotXsM);
  const remove = () => {
    if (selection === null) return;
    if (selection.kind === "region") {
      if (selection.point !== undefined) edit(removePoint(drawing, selection.index, selection.point));
      else edit(removeRegion(drawing, selection.index));
    } else if (selection.kind === "surface" || selection.kind === "water_table") {
      if (selection.point !== undefined) edit(removeCurvePoint(drawing, selection.kind, selection.point));
      else edit(setCurve(drawing, selection.kind, null));
    } else if (selection.kind === "receiver") {
      edit(removeReceiver(drawing, selection.index));
    } else {
      edit(removeShot(drawing, selection.index, shotXsM, shotZsM));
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
      else if (command && letter === "s") void save();
      else if (command || event.altKey) return;
      else if (event.key === "Delete" || event.key === "Backspace") remove();
      else if (event.key === "Escape") setSelection(null);
      else if (letter === "f") setFitted((count) => count + 1);
      else if (letter === "n") setSnap((on) => !on);
      else {
        const found = TOOLS.find((one) => one.key === letter);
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

  // Each said once: the domain's route refuses what the preview's does.
  const problems = [
    ...new Set([
      ...refusals.map((refusal) => worded(refusal, names)),
      ...(preview?.empty ? [preview.empty] : []),
      ...domainRefusal,
    ]),
  ];
  const status = saving ? "Saving…" : dirty ? "Unsaved changes" : "Saved";
  const shotCount = preview?.shot_positions_m.length;

  return (
    <>
      <div className="modeling-editor">
        <nav className="tool-rail" role="toolbar" aria-label="Tools" aria-orientation="vertical">
          {TOOLS.map((one) => (
            <button
              key={one.tool}
              type="button"
              aria-pressed={tool === one.tool}
              aria-label={one.label}
              data-tip={`${one.label} (${one.key.toUpperCase()})${offered(one.tool) ? "" : "\nThe soils' only: make a region a soil first"}`}
              data-tip-place="right"
              disabled={!offered(one.tool)}
              onClick={() => setTool(one.tool)}
            >
              {one.icon}
            </button>
          ))}
          <hr />
          <button
            type="button"
            aria-pressed={smooth}
            aria-label="Draw smooth"
            data-tip="Draw layers, outlines, the surface and the water table smooth"
            data-tip-place="right"
            onClick={() => setSmooth(!smooth)}
          >
            {smooth ? <SmoothIcon /> : <StraightIcon />}
          </button>
          <button
            type="button"
            aria-pressed={snap}
            aria-label="Snap to cells"
            data-tip="Snap to the grid's cells (N)"
            data-tip-place="right"
            onClick={() => setSnap(!snap)}
          >
            <SnapIcon />
          </button>
          <hr />
          <button
            type="button"
            aria-label="Undo"
            data-tip="Undo (Ctrl+Z)"
            data-tip-place="right"
            disabled={!history.past.length}
            onClick={() => travel(undo(history))}
          >
            <UndoIcon />
          </button>
          <button
            type="button"
            aria-label="Redo"
            data-tip="Redo (Ctrl+Shift+Z)"
            data-tip-place="right"
            disabled={!history.future.length}
            onClick={() => travel(redo(history))}
          >
            <RedoIcon />
          </button>
          <button
            type="button"
            aria-label="Fit the section"
            data-tip="Fit the section (F)"
            data-tip-place="right"
            onClick={() => setFitted((count) => count + 1)}
          >
            <FitIcon />
          </button>
        </nav>

        <div className="stage">
          <Card
            title={name}
            icon={<StrataIcon size={17} />}
            className="section-card"
            aside={
              <>
                <span role="status">
                  <Badge tone={dirty ? "warn" : "ok"}>{status}</Badge>
                </span>
                <button
                  type="button"
                  className="secondary"
                  onClick={() => void save()}
                  disabled={!dirty || saving}
                  data-tip="Save (Ctrl+S)"
                >
                  Save
                </button>
              </>
            }
          >
            <Section
              drawing={drawing}
              soils={soils}
              preview={preview}
              picture={picture}
              domain={domain}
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
          {(problems.length > 0 || notice) && (
            <div className="problems">
              {notice && (
                <Failed
                  title={notice.title}
                  action={
                    <button type="button" className="ghost" onClick={() => setNotice(null)}>
                      Dismiss
                    </button>
                  }
                >
                  {notice.reason}
                </Failed>
              )}
              {problems.map((problem) => (
                <Callout key={problem} tone="warn">
                  {problem}
                </Callout>
              ))}
            </div>
          )}
        </div>

        <aside className="side-panel" aria-label="The drawing's settings">
          <Tabs
            label="Settings"
            className="side-tabs segmented"
            value={tab}
            tabs={TABS.map(([id, label]) => ({ value: id, label }))}
            onChange={setTab}
          />
          <div className="side-body" role="tabpanel">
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
        missing={machine && machine.specfem2d === null ? ["SPECFEM2D"] : []}
        whole={{
          stop: "The line made before stays as it was, its records and wave fields; only what this making made is dropped",
          stopped: "the line as it was before",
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
                <b>{plural(shotCount, "shot")}</b> to make
              </span>
            )}
            <WorkersField workers={workers} setWorkers={setWorkers} tip="SPECFEM2D runs at once, a core each" />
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
