// The profile's source: its wavelet (the function each shot sends and its parameters, or a file of
// its samples kept in the drawing's folder), plotted as the server samples it: in time and its
// amplitude spectrum.

import { useEffect, useMemo, useRef, useState } from "react";
import { Failed, FieldError, NumberField, Refusals, SelectField } from "../../kit/kit";
import type { Bounds } from "../../kit/numbers";
import { vizPalette } from "../../plots/palette";
import { num } from "../../kit/numbers";
import { LinePlot } from "../../plots/LinePlot";
import { useTheme } from "../../theme";
import { refusalsOf, type Refusal } from "../../api";
import { api, isWithin, refusedAt, said } from "../api";
import type { WaveletKind } from "../model";
import { Group } from "./Group";
import type {
  SchemaAnyWavelet as Wavelet,
  SchemaFileWavelet as FileWavelet,
  SchemaShotSource as Source,
  SchemaWaveletPlot as WaveletPlot,
} from "../../schema";

// The wavelet's plots: as tall, its amplitude a little past its peak.
const PLOT_HEIGHT_PX = 170;
const AMPLITUDE_REACH = 1.1;

// A parameter's bounds as sigpipe's: above 0, but where it says otherwise.
const ABOVE_ZERO: Bounds = { gt: 0 };

/** A parameter's bounds: fixed, or by the wavelet's other values (`values`), as sigpipe orders
 * them (a band's ends, a sweep's, Ormsby's corners, a taper within its sweep). */
type ParameterBounds = Bounds | ((values: Record<string, number>) => Bounds);

/** Each kind's name, its parameters (each one's field, label, unit (none: a number), meaning and
 * bounds (none: above 0); a file's are its samples), and the one that sets its spectrum's top
 * (`top`: cautioned where the spectrum reaches past the records' Nyquist). */
const KINDS: {
  [K in WaveletKind]: { name: string; parameters: [string, string, string | undefined, string, ParameterBounds?][]; top?: string };
} = {
  band: {
    name: "Band (from onset)",
    top: "max_frequency_hz",
    parameters: [
      ["min_frequency_hz", "From", "Hz", "Where its flat band begins", (values) => ({ gt: 0, lt: values.max_frequency_hz })],
      ["max_frequency_hz", "To", "Hz", "Where its flat band ends", (values) => ({ gt: values.min_frequency_hz })],
    ],
  },
  ricker: { name: "Ricker", top: "peak_frequency_hz", parameters: [["peak_frequency_hz", "Peak at", "Hz", "Where its spectrum peaks"]] },
  ormsby: {
    name: "Ormsby",
    top: "fall_end_frequency_hz",
    parameters: [
      [
        "rise_start_frequency_hz",
        "Rises from",
        "Hz",
        "Where its spectrum starts rising",
        (values) => ({ gt: 0, lt: values.rise_end_frequency_hz }),
      ],
      [
        "rise_end_frequency_hz",
        "Flat from",
        "Hz",
        "Where its spectrum reaches its full level",
        (values) => ({ gt: values.rise_start_frequency_hz, max: values.fall_start_frequency_hz }),
      ],
      [
        "fall_start_frequency_hz",
        "Flat to",
        "Hz",
        "Where its spectrum begins to fall",
        (values) => ({ min: values.rise_end_frequency_hz, lt: values.fall_end_frequency_hz }),
      ],
      ["fall_end_frequency_hz", "Gone at", "Hz", "Where its spectrum reaches zero", (values) => ({ gt: values.fall_start_frequency_hz })],
      ["pulse_duration_s", "Length", "s", "Pulse length around its peak"],
    ],
  },
  klauder: {
    name: "Klauder (sweep)",
    top: "end_frequency_hz",
    parameters: [
      ["start_frequency_hz", "Sweep from", "Hz", "The sweep's first frequency", (values) => ({ gt: 0, lt: values.end_frequency_hz })],
      ["end_frequency_hz", "Sweep to", "Hz", "The sweep's last frequency", (values) => ({ gt: values.start_frequency_hz })],
      ["sweep_duration_s", "Sweep length", "s", "How long the sweep lasts", (values) => ({ gt: 0, min: 2 * values.taper_duration_s })],
      ["taper_duration_s", "Taper", "s", "Taper length at each end", (values) => ({ min: 0, max: values.sweep_duration_s / 2 })],
      ["pulse_duration_s", "Length", "s", "Pulse length around its peak"],
    ],
  },
  sinusoid: {
    name: "Sinusoid",
    top: "frequency_hz",
    parameters: [
      ["frequency_hz", "Frequency", "Hz", "The sinusoid's frequency"],
      ["cycle_count", "Cycles", undefined, "Number of periods, Hann-tapered"],
    ],
  },
  file: { name: "From a file", parameters: [] },
};

/** The source of the drawing `drawing` (its name): its wavelet's kind, then its parameters or its
 * file, and its plot. A file chosen is the profile's once one is given. */
export function SourceGroup({
  drawing,
  source,
  samplingFrequencyHz,
  refusals,
  onChange,
}: {
  drawing: string;
  source: Source;
  /** The records' sampling (Hz): their Nyquist the most the source's spectrum should reach. */
  samplingFrequencyHz: number;
  refusals: Refusal[];
  onChange(next: Source): void;
}) {
  const { wavelet } = source;
  // The wavelet's highest frequency, as the server draws it (null: not drawn).
  const [highestHz, setHighestHz] = useState<number | null>(null);
  const nyquistHz = samplingFrequencyHz / 2;
  const pastNyquist = highestHz !== null && highestHz > nyquistHz ? `Past the records' Nyquist (${num(nyquistHz)} Hz)` : undefined;
  const values = wavelet as unknown as Record<string, number>;
  // From a file chosen, none given yet: the profile's wavelet as it is until one is.
  const [fileChosen, setFileChosen] = useState(false);
  // The name of the file given, which the profile's file was kept from (held here: the part's fields
  // are made anew as its plots come and go).
  const [given, setGiven] = useState<string | null>(null);
  // Each kind as it begins when chosen, the server's (PAC's: its band given, as sigpipe requires).
  const [begun, setBegun] = useState<readonly Wavelet[]>([]);
  useEffect(() => {
    api.wavelets().then(setBegun, () => setBegun([]));
  }, []);
  const kind = fileChosen ? "file" : wavelet.kind;
  // What the server refuses of the source with no field shown to say it (its wavelet's own), under
  // its fields.
  const shownFields = kind === "file" ? [] : KINDS[wavelet.kind].parameters.map(([field]) => field);
  const unsaid = refusedAt(
    refusals.filter((refusal) => !shownFields.some((field) => isWithin(refusal, ["profile", "source", "wavelet", wavelet.kind, field]))),
    ["profile", "source"],
  );
  const choose = (chosen: WaveletKind) => {
    setFileChosen(chosen === "file" && wavelet.kind !== "file");
    if (chosen === "file") return;
    const take = (kinds: readonly Wavelet[]) => {
      const chosenWavelet = kinds.find((one) => one.kind === chosen);
      if (chosenWavelet) onChange({ ...source, wavelet: chosenWavelet });
    };
    // Chosen before the kinds came: taken once they do.
    if (begun.length > 0) take(begun);
    else
      api.wavelets().then(
        (kinds) => {
          setBegun(kinds);
          take(kinds);
        },
        () => undefined,
      );
  };
  return (
    <Group title="Source" plots={!fileChosen}>
      <SelectField label="Function" title="Wavelet formula or file" value={kind} onChange={(chosen) => choose(chosen as WaveletKind)}>
        {Object.entries(KINDS).map(([kind, { name }]) => (
          <option key={kind} value={kind}>
            {name}
          </option>
        ))}
      </SelectField>
      {kind === "file" ? (
        <WaveletFile
          drawing={drawing}
          wavelet={wavelet.kind === "file" ? wavelet : null}
          given={given}
          onKept={(kept, name) => {
            setFileChosen(false);
            setGiven(name);
            onChange({ ...source, wavelet: kept });
          }}
        />
      ) : (
        KINDS[wavelet.kind].parameters.map(([field, label, unit, meaning, bounds = ABOVE_ZERO]) => (
          <NumberField
            key={`${wavelet.kind} ${field}`}
            label={label}
            unit={unit}
            {...(typeof bounds === "function" ? bounds(values) : bounds)}
            takenOnLeave
            title={meaning}
            value={values[field]}
            error={refusedAt(refusals, ["profile", "source", "wavelet", wavelet.kind, field])[0]}
            warning={field === KINDS[wavelet.kind].top ? pastNyquist : undefined}
            onChange={(value) => onChange({ ...source, wavelet: { ...wavelet, [field]: value } })}
          />
        ))
      )}
      <Refusals reasons={unsaid} />
      {!fileChosen && <WaveletFigure drawing={drawing} wavelet={wavelet} onHighest={setHighestHz} />}
    </Group>
  );
}

/** The wavelet's file: the one the profile reads (its path from the drawing's folder, kept from the
 * file `given`), and one given in its place, kept in the drawing's folder (the server's refusal,
 * sigpipe's, said under it). */
function WaveletFile({
  drawing,
  wavelet,
  given,
  onKept,
}: {
  drawing: string;
  wavelet: FileWavelet | null;
  given: string | null;
  onKept(kept: FileWavelet, name: string): void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [refusal, setRefusal] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const give = async (file: File) => {
    setSending(true);
    try {
      const kept = await api.waveletFile(drawing, file);
      setRefusal(null);
      onKept(kept, file.name);
    } catch (failure) {
      setRefusal(said(failure).join(" "));
    } finally {
      setSending(false);
    }
  };
  return (
    <div className="wavelet-file">
      <p className="note">
        {wavelet === null
          ? "Two columns: time (s) and amplitude. # starts a comment."
          : `The profile reads ${wavelet.path} in the drawing's folder${given ? `, kept from ${given}` : ""}.`}
      </p>
      <input
        ref={input}
        type="file"
        hidden
        aria-label="The wavelet's file"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) void give(file);
        }}
      />
      <button type="button" className="secondary" disabled={sending} onClick={() => input.current?.click()}>
        {sending ? "Reading…" : wavelet === null ? "Choose a file" : "Another file"}
      </button>
      {refusal && <FieldError>{refusal}</FieldError>}
    </div>
  );
}

/** The wavelet of the drawing `drawing` in time (ms from its time zero, its onset on the left) and
 * its amplitude spectrum, its band shaded; or why it is refused. */
/** `wavelet` drawn, its highest frequency told (`onHighest`: null while it cannot be drawn). */
function WaveletFigure({ drawing, wavelet, onHighest }: { drawing: string; wavelet: Wavelet; onHighest(hz: number | null): void }) {
  const [plot, setPlot] = useState<WaveletPlot | null>(null);
  const [refusal, setRefusal] = useState<string[]>([]);
  const theme = useTheme();
  const { series, seriesSoft, muted } = vizPalette(theme);
  useEffect(() => {
    let current = true;
    api.wavelet(drawing, wavelet).then(
      (found) => {
        if (!current) return;
        setPlot(found);
        setRefusal([]);
        onHighest(found.highest_frequency_hz);
      },
      (failure) => {
        if (!current) return;
        const reasons = refusedAt(refusalsOf(failure), ["wavelet", wavelet.kind]);
        setPlot(null);
        onHighest(null);
        setRefusal(reasons.length > 0 ? reasons : said(failure));
      },
    );
    return () => {
      current = false;
    };
  }, [drawing, wavelet, onHighest]);
  // What is plotted: the times in ms, as the axis says; the band shaded under the spectrum.
  const shown = useMemo(() => {
    if (!plot) return null;
    const lastFrequencyHz = plot.frequencies_hz[plot.frequencies_hz.length - 1];
    return {
      pulse: plot.times_s.map((timeS, i): [number, number] => [timeS * 1_000, plot.samples[i]]),
      spectrum: plot.frequencies_hz.map((frequencyHz, i): [number, number] => [frequencyHz, plot.amplitudes[i]]),
      timeRangeMs: [plot.times_s[0] * 1_000, plot.times_s[plot.times_s.length - 1] * 1_000] as const,
      frequencyRangeHz: [0, lastFrequencyHz] as const,
      band: [
        [plot.min_frequency_hz, 0],
        [plot.min_frequency_hz, AMPLITUDE_REACH],
        [plot.max_frequency_hz, AMPLITUDE_REACH],
        [plot.max_frequency_hz, 0],
      ] as [number, number][],
    };
  }, [plot]);

  return (
    <figure className="wavelet" aria-label="The source's wavelet">
      {refusal.length > 0 && (
        <Failed title="The wavelet could not be drawn">{refusal.join(" ")}</Failed>
      )}
      {plot && shown && (
        <>
          <LinePlot
            series={[{ label: "Wavelet", color: series, points: shown.pulse }]}
            refs={plot.lead_time_s > 0 ? [{ axis: "x", at: 0, label: "Time zero", color: muted, dash: [5, 4] }] : []}
            xRange={shown.timeRangeMs}
            yRange={[-AMPLITUDE_REACH, AMPLITUDE_REACH]}
            resetKey={plot}
            height={PLOT_HEIGHT_PX}
            xLabel="Time (ms)"
            yLabel="Amplitude"
            legend={
              plot.lead_time_s > 0 ? (
                <span>
                  <i className="dashed" style={{ color: muted }} />
                  Time zero at its peak, {num(plot.lead_time_s * 1_000)} ms after its onset
                </span>
              ) : (
                <span>Time zero at its onset</span>
              )
            }
          />
          <LinePlot
            series={[{ label: "Spectrum", color: series, points: shown.spectrum }]}
            areas={[{ color: seriesSoft, polygon: shown.band }]}
            xRange={shown.frequencyRangeHz}
            yRange={[0, AMPLITUDE_REACH]}
            resetKey={plot}
            height={PLOT_HEIGHT_PX}
            xLabel="Frequency (Hz)"
            yLabel="Amplitude"
            legend={
              <span>
                <i className="area" style={{ background: seriesSoft }} />
                Band {num(plot.min_frequency_hz)} to {num(plot.max_frequency_hz)} Hz
              </span>
            }
          />
        </>
      )}
    </figure>
  );
}
