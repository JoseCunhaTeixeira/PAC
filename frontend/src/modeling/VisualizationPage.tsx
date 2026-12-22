// Modeling's Visualization: a modeled profile, read from its own folder, laid out as Processing's
// Visualization lays out a run: the views' tabs over the profile from above in one card, a shot
// picked there (or stepped to) for the views by shot, the view in its own card under it. Its
// model (a property, or a soil drawing's soils, over the section as the Drawing page draws it),
// the picked shot's run's mesh, its record as wiggles, and its waves (kept when the profile was modeled,
// played from their files). What is shown lives in the address (profile, view, shot, the model's
// property), so a reload or a link shows it again; opened from the menu, it shows what it showed
// last in the tab.

import { useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { API, DRAWINGS, messageOf } from "../api";
import { useAddress } from "../components/address";
import { EyeIcon, FolderIcon, MeshIcon, PulseIcon, StrataIcon, TrashIcon, WavesIcon } from "../kit/icons";
import { AskInPlace, Callout, Empty, Failed, Loading, Page, SelectField, Tabs } from "../kit/kit";
import { ProfileCard, RecordCard } from "../plots/Gather";
import { useProfileRecords } from "../plots/useProfileRecords";
import { useJson } from "../kit/useJson";
import { api, profileUrls } from "./api";
import { erasedNote } from "./modeledProfile";
import type { Shown } from "./shown";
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
const PLACE_KEY = "pac.modeling.visualization.place@2";

export default function ModelingVisualizationPage() {
  // Opened from the menu (no address of its own): where it was, for this tab; kept as it goes.
  const [params, update] = useAddress(PLACE_KEY);

  // The modeled profiles: the synthetic profiles, listed again once one is erased, the erased one left
  // out until the list comes back without it.
  const [listings, setListings] = useState(0);
  const [erased, setErased] = useState<string | null>(null);
  const profiles = useJson<ListedProfile[]>(`${API}/profiles`, listings);
  const listed = (profiles.data ?? []).filter((profile) => profile.record_kind === "synthetic").map((profile) => profile.name);
  if (erased !== null && profiles.data && !listed.includes(erased)) setErased(null);
  const modeled = listed.filter((name) => name !== erased);
  // The profile asked to be erased (asked on the page first), and why its erase was refused.
  const [erasing, setErasing] = useState(false);
  const [notErased, setNotErased] = useState<string | null>(null);
  // Whether the profile shown has a drawing (null: not known yet): one without (a library's) goes
  // with its whole folder.
  const drawings = useJson<DrawingsAndStarts>(DRAWINGS);
  const erase = (name: string) => {
    setErasing(false);
    api.eraseProfile(name).then(
      () => {
        setNotErased(null);
        setErased(name);
        update({ profile: null, shot: null });
        setListings((count) => count + 1);
      },
      (failure: unknown) => setNotErased(messageOf(failure)),
    );
  };
  // The profile asked, or with none the first; one not modeled (erased since, or none such) said, none
  // shown in its place.
  const asked = params.get("profile");
  const profile = asked !== null ? (modeled.includes(asked) ? asked : null) : (modeled[0] ?? null);
  const unknown = asked !== null && profiles.data !== null && profile === null;
  // The view in the address's `tab`, as Processing's Visualization names its stage.
  const view = VIEWS.some((one) => one.view === params.get("tab")) ? (params.get("tab") as View) : "model";
  const shot = params.get("shot");

  return (
    <div className="viz">
      <Page
        icon={<EyeIcon size={24} />}
        title="Visualization"
        subtitle="A profile's model, meshes, shots and waves"
        art="modeling-visualization"
        actions={
          modeled.length > 0 && (
            <>
              <SelectField
                label="Profile"
                value={profile ?? ""}
                onChange={(next) => update({ profile: next, shot: null })}
                icon={<FolderIcon size={15} />}
              >
                {profile === null && (
                  <option value="" disabled hidden>
                    Choose a profile…
                  </option>
                )}
                {modeled.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </SelectField>
              {/* Its erasure asked over its bin. */}
              <AskInPlace
                asked={erasing && profile !== null}
                question={`Erase ${profile ?? ""}?`}
                removeLabel="Erase the profile"
                erases={erasedNote(drawings.data ? drawings.data.drawings.includes(profile ?? "") : null)}
                onKeep={() => setErasing(false)}
                onRemove={() => {
                  if (profile !== null) erase(profile);
                }}
              >
                <button
                  type="button"
                  className="icon danger toolbar-icon"
                  aria-label="Erase the profile shown"
                  data-tip={"Erase the profile shown\nIts records and waves are erased"}
                  onClick={() => setErasing(true)}
                >
                  <TrashIcon size={16} />
                </button>
              </AskInPlace>
            </>
          )
        }
      >
        {notErased && <Failed title="The profile was not erased">{notErased}</Failed>}
        {unknown && <Callout tone="warn">No profile {asked}. Choose another.</Callout>}
        {profiles.error && <Failed title="The modeled profiles could not be listed">{profiles.error}</Failed>}
        {profiles.loading && <Loading what="Listing the modeled profiles…" height={160} />}
        {profiles.data && modeled.length === 0 && (
          <Empty title="No profile modeled yet">
            Draw a ground on the <Link to="/modeling/drawing">Drawing page</Link>, then model its profile.
          </Empty>
        )}
        {profile !== null && (
          <ModeledProfileViews
            key={profile}
            profile={profile}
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

/** Profile `profile`'s views: their tabs over the profile from above in one card, `view` chosen, and the
 * view under it; the shot picked the address's (`shot`: null, or one not the profile's: its first),
 * picked on the profile or stepped to for the views by shot, every shot its run models selected on the
 * Meshes tab; on the Model tab, none, a click on a shot showing its record. `update` changes the
 * address. */
function ModeledProfileViews({
  profile,
  view,
  shot,
  shown,
  update,
}: {
  profile: string;
  view: View;
  shot: string | null;
  shown: Shown | null;
  update: (changes: Record<string, string | null>) => void;
}) {
  const { read, files: shots, geometry: fromAbove } = useProfileRecords(profile);
  // Each shot's run, by its record: the Meshes tab's.
  const meshes = useJson<Record<string, string>>(profileUrls.meshes(profile));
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
  if (view === "model") panel = <ModelPanel profile={profile} shown={shown} onShown={(next) => update({ shown: next })} />;
  else if (read.error) panel = <Failed title="The profile's shots could not be listed">{read.error}</Failed>;
  else if (!read.data) panel = <Loading what="Listing the profile's shots…" height={360} />;
  else if (picked === null) panel = <Empty title="The profile has no shots." />;
  else if (view === "meshes")
    panel = <MeshesPanel profile={profile} shots={shots} shot={picked} shotRuns={shotRuns} error={meshes.error} onShot={onShot} />;
  else if (view === "shots")
    panel = <RecordCard profile={profile} kind="shot" files={shots} shown={picked} onFile={onShot} geometry={fromAbove} />;
  else panel = <WavesPanel profile={profile} shots={shots} shot={picked} onShot={onShot} />;
  return (
    <div className="modeling modeled-profile-views">
      <ProfileCard profile={fromAbove} shown={view === "model" ? null : picked} selection={selection} onShot={pick} tabs={tabs} />
      {panel}
    </div>
  );
}
