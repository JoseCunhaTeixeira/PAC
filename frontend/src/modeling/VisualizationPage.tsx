// Modeling's Visualization: a made line, read from its own folder. Its model (a property, or a
// soil drawing's soils, over the section as the Computing page draws it), its runs' meshes, its
// shots as wiggles, and a shot's waves (watched by one SPECFEM2D run, then played from their
// files). What is shown lives in the address (line, view, shot, mesh, the model's property), so a
// reload or a link shows it again; opened from the menu, it shows what it showed last in the tab.

import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { API } from "../api";
import { useAddress } from "../components/address";
import { EyeIcon, FolderIcon, MeshIcon, PulseIcon, StrataIcon, WavesIcon } from "../kit/icons";
import { Empty, Failed, Loading, Page, SelectField, Tabs } from "../kit/kit";
import { RecordsOnly } from "../plots/Gather";
import { useJson } from "../kit/useJson";
import type { Shown } from "./madeLine";
import { MeshesPanel } from "./visualization/MeshesPanel";
import { ModelPanel } from "./visualization/ModelPanel";
import { WavesPanel } from "./visualization/WavesPanel";
import "./modeling.css";
import type { SchemaListedProfile as ListedProfile } from "../schema";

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

  // The made lines: the synthetic profiles.
  const profiles = useJson<ListedProfile[]>(`${API}/profiles`);
  const made = (profiles.data ?? []).filter((profile) => profile.record_kind === "synthetic").map((profile) => profile.name);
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
        subtitle="A made line: its model, its meshes, its shots and their waves"
        art="modeling"
        actions={
          made.length > 0 && (
            <SelectField
              label="Line"
          title="The made line shown: a drawing whose records were made"
              value={line ?? ""}
              onChange={(next) => update({ line: next, shot: null, mesh: null })}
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
        {profiles.error && <Failed title="The made lines could not be listed">{profiles.error}</Failed>}
        {profiles.loading && <Loading what="Listing the made lines…" height={160} />}
        {profiles.data && line === null && (
          <Empty title="No line made yet">
            Draw a ground on the <Link to="/modeling">Computing page</Link>, then make its line.
          </Empty>
        )}
        {line !== null && (
          <div className="modeling made-line-views">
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
            {view === "model" && (
              <ModelPanel
                key={line}
                line={line}
                shown={params.get("shown") as Shown | null}
                onShown={(shown) => update({ shown })}
              />
            )}
            {view === "meshes" && (
              <MeshesPanel key={line} line={line} run={params.get("mesh")} onRun={(run) => update({ mesh: run })} />
            )}
            {view === "shots" && (
              <RecordsOnly key={line} profile={line} file={shot} onFile={(file) => update({ shot: file })} kind="shot" line />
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
