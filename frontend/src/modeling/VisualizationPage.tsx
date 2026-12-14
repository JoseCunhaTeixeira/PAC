// Modeling's Visualization: a made line, read from its own folder, laid out as Processing's
// Visualization lays out a run: the views' tabs over the line from above in one card, a shot
// picked there (or stepped to) for the views by shot, the view in its own card under it. Its
// model (a property, or a soil drawing's soils, over the section as the Drawing page draws it),
// the picked shot's run's mesh, its record as wiggles, and its waves (kept when the line was made,
// played from their files). What is shown lives in the address (line, view, shot, the model's
// property), so a reload or a link shows it again; opened from the menu, it shows what it showed
// last in the tab.

import { useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { API, messageOf } from "../api";
import { useAddress } from "../components/address";
import { EyeIcon, FolderIcon, MeshIcon, PulseIcon, StrataIcon, TrashIcon, WavesIcon } from "../kit/icons";
import { Callout, Empty, Failed, Loading, Page, SelectField, Tabs } from "../kit/kit";
import { LineCard, RecordCard } from "../plots/Gather";
import { useProfileRecords } from "../plots/useProfileRecords";
import { useJson } from "../kit/useJson";
import { api, DRAWINGS, lineUrls } from "./api";
import type { Shown } from "./madeLine";
import { MeshesPanel } from "./visualization/MeshesPanel";
import { ModelPanel } from "./visualization/ModelPanel";
import { WavesPanel } from "./visualization/WavesPanel";
import "./modeling.css";
import type { SchemaDrawingsAndStarts as DrawingsAndStarts, SchemaListedProfile as ListedProfile } from "../schema";

type View = "model" | "meshes" | "shots" | "waves";

const VIEWS: { view: View; label: string; icon: ReactNode }[] = [
  { view: "model", label: "Model", icon: <StrataIcon size={15} /> },
  { view: "meshes", label: "Meshes", icon: <MeshIcon size={15} /> },
  { view: "shots", label: "Shots", icon: <PulseIcon size={15} /> },
  { view: "waves", label: "Waves", icon: <WavesIcon size={15} /> },
];

// Where the page was: its address's query, for this tab.
const PLACE_KEY = "pac.modeling.visualization.place";

export default function ModelingVisualizationPage() {
  // Opened from the menu (no address of its own): where it was, for this tab; kept as it goes.
  const [params, update] = useAddress(PLACE_KEY);

  // The made lines: the synthetic profiles, listed again once one is erased, the erased one left
  // out until the list comes back without it.
  const [listings, setListings] = useState(0);
  const [erased, setErased] = useState<string | null>(null);
  const profiles = useJson<ListedProfile[]>(`${API}/profiles`, listings);
  const listed = (profiles.data ?? []).filter((profile) => profile.record_kind === "synthetic").map((profile) => profile.name);
  if (erased !== null && profiles.data && !listed.includes(erased)) setErased(null);
  const made = listed.filter((name) => name !== erased);
  // The line asked to be erased (asked on the page first), and why its erase was refused.
  const [erasing, setErasing] = useState(false);
  const [notErased, setNotErased] = useState<string | null>(null);
  // Whether the line shown has a drawing (null: not known yet): one without (a library's) goes
  // with its whole folder.
  const drawings = useJson<DrawingsAndStarts>(DRAWINGS);
  const erase = (name: string) => {
    setErasing(false);
    api.eraseLine(name).then(
      () => {
        setNotErased(null);
        setErased(name);
        update({ line: null, shot: null });
        setListings((count) => count + 1);
      },
      (failure: unknown) => setNotErased(messageOf(failure)),
    );
  };
  const asked = params.get("line");
  const line = asked !== null && made.includes(asked) ? asked : (made[0] ?? null);
  // The view in the address's `tab`, as Processing's Visualization names its stage.
  const view = VIEWS.some((one) => one.view === params.get("tab")) ? (params.get("tab") as View) : "model";
  const shot = params.get("shot");

  return (
    <div className="viz">
      <Page
        icon={<EyeIcon size={24} />}
        title="Visualization"
        subtitle="A made line's model, meshes, shots and waves"
        art="modeling-visualization"
        actions={
          made.length > 0 && (
            <>
              <SelectField
                label="Line"
                title="The made line shown"
                value={line ?? ""}
                onChange={(next) => update({ line: next, shot: null })}
                icon={<FolderIcon size={15} />}
              >
                {made.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </SelectField>
              <button
                type="button"
                className="icon danger toolbar-icon"
                aria-label="Erase the line shown"
                data-tip={"Erase the line shown\nIts records and waves are erased"}
                onClick={() => setErasing(true)}
              >
                <TrashIcon size={16} />
              </button>
            </>
          )
        }
      >
        {erasing && line !== null && (
          <Callout
            tone="warn"
            title={`Erase ${line}?`}
            action={
              <>
                <button type="button" className="secondary" onClick={() => setErasing(false)}>
                  Keep it
                </button>
                <button type="button" className="danger" onClick={() => erase(line)}>
                  Erase the line
                </button>
              </>
            }
          >
            {erasedNote(drawings.data ? drawings.data.drawings.includes(line) : null)}
          </Callout>
        )}
        {notErased && <Failed title="The line was not erased">{notErased}</Failed>}
        {profiles.error && <Failed title="The made lines could not be listed">{profiles.error}</Failed>}
        {profiles.loading && <Loading what="Listing the made lines…" height={160} />}
        {profiles.data && line === null && (
          <Empty title="No line made yet">
            Draw a ground on the <Link to="/modeling/drawing">Drawing page</Link>, then make its line.
          </Empty>
        )}
        {line !== null && (
          <MadeLineViews
            key={line}
            line={line}
            view={view}
            shot={shot}
            shown={params.get("shown") as Shown | null}
            update={update}
          />
        )}
      </Page>
    </div>
  );
}

/** Line `line`'s views: their tabs over the line from above in one card, `view` chosen, and the
 * view under it; the shot picked the address's (`shot`: null, or one not the line's: its first),
 * picked on the line or stepped to for the views by shot, every shot its run makes selected on the
 * Meshes tab; on the Model tab, none, a click on a shot showing its record. `update` changes the
 * address. */
function MadeLineViews({
  line,
  view,
  shot,
  shown,
  update,
}: {
  line: string;
  view: View;
  shot: string | null;
  shown: Shown | null;
  update: (changes: Record<string, string | null>) => void;
}) {
  const { read, files: shots, line: fromAbove } = useProfileRecords(line);
  // Each shot's run, by its record: the Meshes tab's.
  const meshes = useJson<Record<string, string>>(lineUrls.meshes(line));
  const picked = shot !== null && shots.includes(shot) ? shot : (shots[0] ?? null);
  const shotRuns = meshes.data;
  const run = picked !== null && shotRuns ? (shotRuns[picked] as string | undefined) : undefined;
  const selection = view === "meshes" && shotRuns && run !== undefined ? shots.filter((one) => shotRuns[one] === run) : null;
  const pick = (record: string) => update(view === "model" ? { tab: "shots", shot: record } : { shot: record });
  const tabs = (
    <Tabs
      label="Views"
      className="viz-tabs"
      tabClassName="viz-tab"
      value={view}
      tabs={VIEWS.map((one) => ({
        value: one.view,
        label: (
          <>
            {one.icon}
            {one.label}
          </>
        ),
      }))}
      onChange={(next) => update({ tab: next })}
    />
  );
  const onShot = (record: string) => update({ shot: record });
  let panel: ReactNode;
  if (view === "model") panel = <ModelPanel line={line} shown={shown} onShown={(next) => update({ shown: next })} />;
  else if (read.error) panel = <Failed title="The line's shots could not be listed">{read.error}</Failed>;
  else if (!read.data) panel = <Loading what="Listing the line's shots…" height={360} />;
  else if (picked === null) panel = <Empty title="The line has no shots." />;
  else if (view === "meshes")
    panel = <MeshesPanel line={line} shots={shots} shot={picked} shotRuns={shotRuns} error={meshes.error} onShot={onShot} />;
  else if (view === "shots")
    panel = <RecordCard profile={line} kind="shot" files={shots} shown={picked} onFile={onShot} line={fromAbove} />;
  else panel = <WavesPanel line={line} shots={shots} shot={picked} onShot={onShot} />;
  return (
    <div className="modeling made-line-views">
      <LineCard line={fromAbove} shown={view === "model" ? null : picked} selection={selection} onShot={pick} tabs={tabs} />
      {panel}
    </div>
  );
}

/** What erasing the line shown takes away: its records and its shots' waves, its drawing staying
 * where it has one (`drawn`; null: not known yet); without one, its whole folder. */
function erasedNote(drawn: boolean | null): string {
  if (drawn === false)
    return "It has no drawing, so only a script can make it again. This permanently erases its whole folder in data/modeling. Its runs stay in Processing.";
  return drawn
    ? "This permanently erases its records and waves from data/modeling. Its drawing stays on the Drawing page, its runs in Processing."
    : "This permanently erases its records and waves from data/modeling. Its runs stay in Processing.";
}
