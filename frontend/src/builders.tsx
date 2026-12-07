export function buildFilteringParams(m: { method: string; min_frequency: number; max_frequency: number; order: number; }) {
  switch (m.method) {
    case "iir":
      return { method: "iir", min_frequency: m.min_frequency, max_frequency: m.max_frequency, order: m.order };
    default:
      return { method: "none" };
  }
}


// A value left empty (NaN in its field, or null) is sent as none.
export const bound = (value: number | null | undefined) =>
  value !== null && value !== undefined && Number.isFinite(value) ? value : null;


export function buildMutingParams(m: { method: string; min_time: number | null; max_time: number | null; min_velocity: number | null; max_velocity: number | null; pulse_duration: number | null; taper_sample_count: number | null; }) {
  switch (m.method) {
    case "mute":
      // The pulse duration left empty left out: sigpipe's default, one sample; the taper empty, none.
      return {
        method: "mute",
        min_time: bound(m.min_time),
        max_time: bound(m.max_time),
        min_velocity: bound(m.min_velocity),
        max_velocity: bound(m.max_velocity),
        ...(bound(m.pulse_duration) !== null ? { pulse_duration: bound(m.pulse_duration) } : {}),
        taper_sample_count: bound(m.taper_sample_count) ?? 0,
      };
    default:
      return { method: "none" };
  }
}


// The windows' settings sent: a shot distance left empty left out, so that sigpipe's own default
// applies (none; 0 and 1000 m in an older sigpipe, which refuses null).
export function buildWindowing(m: { length: number; step: number; min_distance: number | null; max_distance: number | null; }) {
  const near = bound(m.min_distance);
  const far = bound(m.max_distance);
  return {
    length: m.length,
    step: m.step,
    ...(near !== null ? { min_distance: near } : {}),
    ...(far !== null ? { max_distance: far } : {}),
  };
}


// The trigger is part of the muting: its shift with the muting on (emptied: 0; null, untouched
// on files that differ: each record's own, from its file), none with it off.
// Off, no shift; on, the trigger time typed, empty 0.
export function buildTriggerParams(t: { trigger_time: number | null; }, muting: { method: string; }) {
  if (muting.method !== "mute") return { trigger_time: 0 };
  return { trigger_time: bound(t.trigger_time) ?? 0 };
}


export function buildNormalizationParams(m: { method: string; }) {
  switch (m.method) {
    case "onebit":
      return { method : "onebit"};
    default:
      return { method: "none"};
  }
}


export function buildSelectionParams(m: { method: string; threshold?: number; min_velocity?: number | null; max_velocity?: number | null; }) {
  switch (m.method) {
    case "fk":
      return { method : "fk", threshold : m.threshold, min_velocity: bound(m.min_velocity), max_velocity: bound(m.max_velocity) };
    default:
      return { method: "none"};
  }
}

export function buildStackingParams(m: { method: string; coherence_power?: number; root_order?: number; }) {
  switch (m.method) {
    case "linear":
      return { method : "linear"}
    case "phase_weighted":
      return { method : "phase_weighted", coherence_power : m.coherence_power };
    case "root":
      return { method : "root", root_order : m.root_order };
    default:
      return { method: "none"};
  }
}


export function buildWhiteningParams(m: { method: string; min_frequency?: number; max_frequency?: number; taper_bandwidth?: number; }) {
  switch (m.method) {
    case "onebit":
      return { method : "onebit"};
    case "onebit_apod":
      return { method : "onebit_apod", min_frequency : m.min_frequency, max_frequency : m.max_frequency, taper_bandwidth : m.taper_bandwidth };
    default:
      return { method: "none"};
  }
}
