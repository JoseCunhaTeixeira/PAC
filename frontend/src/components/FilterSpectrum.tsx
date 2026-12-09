import { useState } from "react";
import { API, type Acquisition } from "../api";
import { bandOf, type FilteringState } from "../processing";
import { BoxTools, PlotBox } from "./kit";
import { SpectrumCanvas, type TraceSpectra } from "./SpectrumCanvas";
import { useJson, useShownUnit } from "./viz/useJson";

// The filter's preview on a computing page, as the muting's is: a record's spectra as its saved
// figure draws them (each trace's, at its receiver, the whole of it), the band the filter keeps
// dashed as its cuts are typed.

export function FilterSpectrum({ acquisition, filtering }: { acquisition: Acquisition; filtering: FilteringState }) {
  const profile = acquisition.name;
  // The record chosen while the acquisition holds it, else its first: another acquisition's
  // records follow it.
  const [chosen, setChosen] = useState<string | null>(null);
  const file = chosen !== null && acquisition.files.includes(chosen) ? chosen : (acquisition.files[0] ?? "");
  const loaded = useJson<TraceSpectra>(
    file ? `${API}/spectrum/${encodeURIComponent(profile)}/${encodeURIComponent(file)}` : null,
  );
  // While the next record's spectra load, the last ones stay.
  const spectra = loaded.shown;
  const shownFile = useShownUnit(file, loaded.loading);
  const error = loaded.error;

  // The band an IIR filter keeps: from its low cut to its high cut, when both are numbers (an
  // empty high cut is sigpipe's own: not drawn).
  const bandHz = bandOf(filtering, "FilterIIR") ?? null;

  return (
    <PlotBox>
      <div className="box-head">
        <label className="inline-field">
          Preview on
          <select value={file} onChange={(e) => setChosen(e.target.value)}>
            {acquisition.files.map((f) => (
              <option key={f} value={f}>
                {f}
              </option>
            ))}
          </select>
        </label>
        {spectra && <BoxTools />}
      </div>
      {error && <p style={{ color: "var(--accent)" }}>Error: {error}</p>}
      {spectra && (
        <SpectrumCanvas
          key={shownFile}
          spectra={spectra}
          receiverPositionsM={acquisition.receiver_positions_m.map((position) => position[0])}
          bandHz={bandHz}
        />
      )}
    </PlotBox>
  );
}
