import { useState } from "react";
import { API } from "../api";
import { bandOf, type FilteringState } from "./processing";
import { BoxTools, Failed, Loading, PlotBox } from "../kit/kit";
import { SpectrumCanvas } from "../plots/SpectrumCanvas";
import { useJson, useShownUnit } from "../kit/useJson";
import type { SchemaProfile as Profile } from "../schema";
import type { TraceSpectra } from "../arrays";

// The filter's preview on a computing page, as the muting's is: a record's spectra as its saved
// figure draws them (each trace's, at its receiver, the whole of it), the band the filter keeps
// dashed as its cuts are typed.

export function FilterSpectrum({ acquisition, filtering }: { acquisition: Profile; filtering: FilteringState }) {
  const profile = acquisition.name;
  // The record chosen while the acquisition holds it, else its first: another acquisition's
  // records follow it.
  const [chosen, setChosen] = useState<string | null>(null);
  const files = acquisition.records.map((record) => record.name);
  const file = chosen !== null && files.includes(chosen) ? chosen : (files[0] ?? "");
  const loaded = useJson<TraceSpectra>(
    file ? `${API}/profiles/${encodeURIComponent(profile)}/records/${encodeURIComponent(file)}/spectra` : null,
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
            {files.map((f) => (
              <option key={f} value={f}>
                {f}
              </option>
            ))}
          </select>
        </label>
        {spectra && <BoxTools />}
      </div>
      {error && <Failed title="The record's spectra could not be read">{error}</Failed>}
      {!spectra && loaded.loading && <Loading what="Reading the record's spectra…" height={336} />}
      {spectra && (
        <SpectrumCanvas
          key={shownFile}
          spectra={spectra}
          receiverPositionsM={acquisition.receivers.map((receiver) => receiver.x_m)}
          bandHz={bandHz}
        />
      )}
    </PlotBox>
  );
}
