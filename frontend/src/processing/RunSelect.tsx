import { useEffect } from "react";
import { API } from "../api";
import { Callout, Failed } from "../kit/kit";
import { RunPicker } from "./visualization/RunPicker";
import { newestRun } from "./visualization/format";
import { useJson } from "../kit/useJson";
import type { SchemaProfileRuns as ProfileRuns } from "../schema";

// A run to work on, as Visualization chooses it: a profile, then one of its runs. With none
// chosen yet, the newest run of all.

export function RunSelect({
  folder,
  onChange,
  disabled = false,
}: {
  folder: string;
  onChange: (folder: string) => void;
  /** Frozen: a job runs on the run chosen. */
  disabled?: boolean;
}) {
  const runs = useJson<ProfileRuns[]>(`${API}/runs`);
  const profiles = runs.data ?? [];
  const newest = newestRun(profiles)?.folder;

  useEffect(() => {
    if (!folder && newest) onChange(newest);
  }, [folder, newest, onChange]);

  if (runs.error) return <Failed title="The runs could not be listed">{runs.error}</Failed>;
  if (runs.data && !newest) return <Callout tone="warn" title="No run yet">Compute a profile first.</Callout>;
  const profile = profiles.find((one) => one.runs.some((run) => run.folder === folder))?.profile ?? "";
  return (
    <RunPicker
      profiles={profiles}
      profile={profile}
      folder={folder}
      onChange={(_, next) => onChange(next)}
      recordsOnly={false}
      disabled={disabled}
    />
  );
}
