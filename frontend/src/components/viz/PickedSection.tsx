import { API } from "../../api";
import { ModeHead, PseudoSectionCanvas } from "../PseudoSectionCanvas";
import { MeasureCallout } from "./Measure";
import { Empty, ErrorBox, Skeleton } from "./ui";
import { useJson } from "./useJson";
import type { PseudoSection } from "../../arrays";

/** One mode's picked curves along the line, as Visualization and the picking page show them: its
 * head, then its pseudo-section as the line was saved, read again at each `version` (a run
 * measured, a pick saved); `notSaved` the words for a line whose pseudo-sections are not saved,
 * else the run's Measure in their place (Visualization's). */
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
  version: number;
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
        notSaved !== undefined ? <Empty>{notSaved}</Empty> : <MeasureCallout>{section.error}</MeasureCallout>
      ) : section.missing ? (
        <Empty>{section.error}</Empty>
      ) : section.error ? (
        <ErrorBox message={`Not loaded: ${section.error}`} />
      ) : (
        <Skeleton height={220} />
      )}
    </div>
  );
}
