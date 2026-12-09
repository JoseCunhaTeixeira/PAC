// Modeling's Visualization: a made line, read from its own folder. Its model (a property, or a
// soil drawing's soils, over the section as the Computing page draws it), its runs' meshes, its
// shots as wiggles, and a shot's waves (watched by one SPECFEM2D run, then played from their
// files). What is shown lives in the address (line, view, shot, the model's property), so a reload
// or a link shows it again; opened from the menu, it shows what it showed last in the tab.

import { type ReactNode, useEffect } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { API, type ListedProfile } from "../api";
import { EyeIcon, FolderIcon, MeshIcon, PulseIcon, StrataIcon, WavesIcon } from "../components/icons";
import { Page, SelectField } from "../components/kit";
import { readStored, writeStored } from "../components/stored";
import { RecordsOnly } from "../components/viz/RecordsPanel";
import { Empty, ErrorBox, Skeleton } from "../components/viz/ui";
import { useJson } from "../components/viz/useJson";
import type { Shown } from "./madeLine";
import { MeshesPanel } from "./visualization/MeshesPanel";
import { ModelPanel } from "./visualization/ModelPanel";
import { WavesPanel } from "./visualization/WavesPanel";
import "./modeling.css";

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
  const [params, setParams] = useSearchParams();
  // Opened from the menu (no address of its own): where it was, for this tab; kept as it goes.
  useEffect(() => {
    const here = params.toString();
    if (here) {
      writeStored(PLACE_KEY, here);
      return;
    }
    const last = readStored<string>(PLACE_KEY);
    if (last) Promise.resolve().then(() => setParams(new URLSearchParams(last), { replace: true }));
  }, [params, setParams]);
  const update = (changes: Record<string, string | null>) =>
    setParams(
      (previous) => {
        const next = new URLSearchParams(previous);
        for (const [key, value] of Object.entries(changes)) {
          if (value === null) next.delete(key);
          else next.set(key, value);
        }
        return next;
      },
      { replace: true },
    );

  // The made lines: the synthetic profiles.
  const profiles = useJson<ListedProfile[]>(`${API}/profiles`);
  const made = (profiles.data ?? []).filter((profile) => profile.records === "synthetic").map((profile) => profile.name);
  const asked = params.get("line");
  const line = asked !== null && made.includes(asked) ? asked : (made[0] ?? null);
  const view = VIEWS.some((one) => one.view === params.get("view")) ? (params.get("view") as View) : "model";
  const shot = params.get("shot");

  return (
    <div className="viz">
      <Page
        icon={<EyeIcon size={24} />}
        title="Visualization"
        subtitle="A made line: its model, its meshes, its shots and their waves"
        art="modeling"
        actions={
          made.length > 0 && (
            <SelectField
              label="Line"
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
          )
        }
      >
        {profiles.error && <ErrorBox message={profiles.error} />}
        {!profiles.data && !profiles.error && <Skeleton height={160} />}
        {profiles.data && line === null && (
          <Empty>
            No line made yet: draw a ground on the <Link to="/modeling">Computing page</Link>, then make its line.
          </Empty>
        )}
        {line !== null && (
          <div className="modeling made-line-views">
            <nav className="viz-tabs" aria-label="Views">
              {VIEWS.map((one) => (
                <button
                  key={one.view}
                  type="button"
                  className={`viz-tab${view === one.view ? " active" : ""}`}
                  aria-pressed={view === one.view}
                  onClick={() => update({ view: one.view })}
                >
                  {one.icon}
                  {one.label}
                </button>
              ))}
            </nav>
            {view === "model" && (
              <ModelPanel
                key={line}
                line={line}
                shown={params.get("shown") as Shown | null}
                onShown={(shown) => update({ shown })}
              />
            )}
            {view === "meshes" && <MeshesPanel key={line} line={line} />}
            {view === "shots" && (
              <RecordsOnly key={line} profile={line} file={shot} onFile={(file) => update({ shot: file })} />
            )}
            {view === "waves" && (
              <WavesPanel key={line} line={line} shot={shot} onShot={(file) => update({ shot: file })} />
            )}
          </div>
        )}
      </Page>
    </div>
  );
}
