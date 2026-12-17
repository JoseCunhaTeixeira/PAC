import { useEffect } from "react";
import { API } from "../api";
import { Callout, Failed } from "../kit/kit";
import { RunPicker } from "./visualization/RunPicker";
import { listedOrNewest } from "./visualization/format";
import { useJson } from "../kit/useJson";
import type { SchemaProfileRuns as ProfileRuns } from "../schema";

// A run to work on, as Visualization chooses it: a profile, then one of its runs. With none
// chosen yet, or the one chosen erased since, the newest run of all. The runs read again at each
// `version` (a job holding the chosen run ended: its state and windows as they are now).

export function RunSelect({
  folder,
  onChange,
  disabled = false,
  version = 0,
}: {
  folder: string;
  onChange: (folder: string) => void;
  /** Frozen: a job runs on the run chosen. */
  disabled?: boolean;
  version?: unknown;
}) {
  const runs = useJson<ProfileRuns[]>(`${API}/runs`, version);
  const profiles = runs.data ?? [];
  const chosen = runs.data ? listedOrNewest(runs.data, folder) : folder;

  useEffect(() => {
    if (chosen && chosen !== folder) onChange(chosen);
  }, [chosen, folder, onChange]);

  if (runs.error) return <Failed title="The runs could not be listed">{runs.error}</Failed>;
  if (runs.data && !chosen) return <Callout tone="warn" title="No run yet">Compute a profile first.</Callout>;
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
