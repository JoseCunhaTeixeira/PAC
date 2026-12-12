/** A hover's lines on a page's element (TipLayer's `data-tip`): the thing named in bold, its
 * values on one plain line, then a bullet for each thing worth adding. */
export interface Tip {
  title?: string;
  values?: string;
  notes?: readonly string[];
}

/** What a plot reads under the pointer, at its foot's right, the same on every plot (kit's Plot):
 * the thing there named (a receiver, a window, a picked curve), then its values, each part its
 * quantity's name, its value and its unit ("Position 40.2 m"), the parts joined by "; ". */
export type Readout = readonly string[];

/** A value as a plot reads it, with its axis's name and unit: "Vs (m/s)" and "612" read
 * "Vs 612 m/s"; an axis without a unit ("Amplitude"), "Amplitude 0.87". */
export function reading(label: string, value: string): string {
  const named = /^(.*?)\s*\(([^)]*)\)\s*$/.exec(label);
  return named ? `${named[1]} ${value} ${named[2]}` : `${label} ${value}`;
}

/** `text` begun with a capital, as every text a plot or a page shows begins. */
export function capitalized(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}
