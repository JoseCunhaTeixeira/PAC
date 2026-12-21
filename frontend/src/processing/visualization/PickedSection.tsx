import { API } from "../../api";
import { Empty, Failed, Loading } from "../../kit/kit";
import { ModeHead, PseudoSectionCanvas } from "../../plots/PseudoSectionCanvas";
import { MeasureCallout } from "./Measure";
import { useJson } from "../../kit/useJson";
import type { SchemaPseudoSection as PseudoSection } from "../../schema";

/** One mode's picked curves along the profile, as Visualization and the picking page show them: its
 * head, then its pseudo-section as the profile was saved, read again at each `version` (a run
 * measured, a pick saved, a job holding the run ended); `notSaved` the words for a profile whose
 * pseudo-sections are not saved, else the run's Measure in their place (Visualization's). */
export function PickedSection({
  folder,
  mode,
  count,
  windows,
  axis,
  version,
  marker,
  onPick,
  notSaved,
}: {
  folder: string;
  mode: number;
  count: number;
  windows: number;
  axis: "frequency" | "wavelength";
  version: unknown;
  marker?: number;
  onPick: (positionM: number) => void;
  notSaved?: string;
}) {
  const section = useJson<PseudoSection>(
    count >= 2
      ? `${API}/dispersion/${encodeURIComponent(folder)}/pseudo_sections/${mode}`
      : null,
    version,
  );
  return (
    <div>
      <ModeHead mode={mode} count={count} total={windows} unit="windows" />
      {count < 2 ? (
        <p className="faint">Needs 2 picked windows.</p>
      ) : section.data ? (
        <PseudoSectionCanvas section={section.data} mode={axis} height={220} marker={marker} onPick={onPick} />
      ) : section.needsMeasuring ? (
        notSaved !== undefined ? <Empty title={notSaved} /> : <MeasureCallout>{section.error}</MeasureCallout>
      ) : section.missing ? (
        <Empty title={section.error} />
      ) : section.error ? (
        <Failed title="The pseudo-section could not be read">{section.error}</Failed>
      ) : (
        <Loading what="Reading the pseudo-section…" height={220} />
      )}
    </div>
  );
}
