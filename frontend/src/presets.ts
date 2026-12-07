import { useEffect, useState } from "react";
import { API } from "./api";

// sigpipe's processing settings for a mode, fitted to a profile (GET /presets/{mode}): the
// values a form starts from, and each stage's methods with their own values.
export interface PresetDefaults {
  values: Record<string, Record<string, unknown>>;
  methods: Record<string, Record<string, Record<string, unknown>>>;
}

export function usePreset(mode: string, profile: string) {
  const [preset, setPreset] = useState<PresetDefaults | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch(`${API}/presets/${mode}?profile=${encodeURIComponent(profile)}`)
      .then(async (res) => {
        const body = await res.json().catch(() => null);
        if (!res.ok) throw new Error(body?.detail ?? `HTTP ${res.status}`);
        return body as PresetDefaults;
      })
      .then((data) => {
        if (!cancelled) setPreset(data);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, [mode, profile]);

  return { preset, error };
}

// A stage's form state: the values of all its methods (switching method then keeps sensible
// numbers), overlaid with the preset's own method and values.
export function stage<T>(preset: PresetDefaults, name: string): T {
  const methods = Object.values(preset.methods[name] ?? {});
  return Object.assign({}, ...methods, preset.values[name]) as T;
}

// A bound may be empty (null, or NaN in its field): none, no stand-in value.
export interface MutingState { method: string; min_time: number | null; max_time: number | null; min_velocity: number | null; max_velocity: number | null; pulse_duration: number | null; taper_sample_count: number | null; }
// Empty (null, or NaN once emptied): 0, no shift.
export interface TriggerState { trigger_time: number | null; }

/** The trigger a form starts from: the preset's when given, else empty (unfilled at start, 0). */
export function triggerDefault(preset: PresetDefaults): TriggerState {
  const given = stage<TriggerState>(preset, "trigger").trigger_time;
  return { trigger_time: given !== null && given !== undefined ? given : null };
}
export interface FilteringState { method: string; min_frequency: number; max_frequency: number; order: number; }
export interface StackingState { method: string; coherence_power: number; root_order: number; }
export interface SelectionState { method: string; threshold: number; min_velocity: number | null; max_velocity: number | null; }
export interface WhiteningState { method: string; min_frequency: number; max_frequency: number; taper_bandwidth: number; }
