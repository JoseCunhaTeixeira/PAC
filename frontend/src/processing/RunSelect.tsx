import { useEffect } from "react";
import { Callout, Failed, Loading } from "../kit/kit";
import type { useRuns } from "./railStates";
import { RunPicker } from "./visualization/RunPicker";
import { chosenOrNewest } from "./visualization/format";

/** The page's mark while its runs are listed (`runs`: useRuns), as Visualization's. */
export function RunsLoading({ runs }: { runs: ReturnType<typeof useRuns> }) {
  return runs.loading ? <Loading what="Listing the runs…" height={160} /> : null;
}

// A run to work on, as Visualization chooses it: a profile, then one of its runs (`runs`: useRuns,
// the page's, which shows them loading with RunsLoading). With none chosen yet, the newest run of
// all; one erased since stays chosen, its page saying so.

export function RunSelect({
  runs,
  folder,
  onChange,
  disabled = false,
}: {
  runs: ReturnType<typeof useRuns>;
  folder: string;
  onChange: (folder: string) => void;
  /** Frozen: a job runs on the run chosen. */
  disabled?: boolean;
}) {
  const profiles = runs.data ?? [];
  const chosen = runs.data ? chosenOrNewest(runs.data, folder) : folder;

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
