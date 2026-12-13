import { useCallback, useEffect, useState } from "react";

// What a page keeps when it is left: its choices and its last job, in this tab's session storage.
// The page opened again finds them; another tab, or a new session, starts afresh, and so does a
// browser that refuses the storage (a private window). What every visit keeps (the theme) is in
// the browser's local storage. A key is named `pac.<page>.<what>`, and `@<version>` once what it
// holds changes shape: a tab's older value is then never read as the new one.

type Kept = "session" | "local";

// A number left empty (NaN), which JSON would keep as null: kept as itself, so that the field
// comes back empty, and red where it may not be.
const EMPTY = "__NaN__";

export function readStored<T>(key: string, kept: Kept = "session"): T | undefined {
  try {
    const raw = storage(kept).getItem(key);
    return raw === null
      ? undefined
      : (JSON.parse(raw, (_, value: unknown) => (value === EMPTY ? Number.NaN : value)) as T);
  } catch {
    return undefined;
  }
}

export function writeStored(key: string, value: unknown, kept: Kept = "session"): void {
  try {
    if (value === undefined || value === null || value === "") storage(kept).removeItem(key);
    else
      storage(kept).setItem(
        key,
        JSON.stringify(value, (_, item: unknown) => (typeof item === "number" && Number.isNaN(item) ? EMPTY : item)),
      );
  } catch {
    // refused: the page just starts afresh next time
  }
}

// Read when used, inside a try: a browser refusing the storage throws on the name itself.
function storage(kept: Kept): Storage {
  return kept === "local" ? localStorage : sessionStorage;
}

/** useState, kept under `key` in this tab's session storage, or for every visit (`local`). */
export function useStoredState<T>(key: string, initial: T, kept: Kept = "session") {
  const [value, setValue] = useState<T>(() => readStored<T>(key, kept) ?? initial);
  useEffect(() => {
    writeStored(key, value, kept);
  }, [key, value, kept]);
  return [value, setValue] as const;
}

/** What a page chose in each run (its windows, its modes), kept for the tab under `key`: the run
 * `folder`'s (`none` until one is chosen there), and how to change it (a value, or how to change
 * the last one). */
export function useStoredByRun<T>(key: string, folder: string, none: T) {
  const [chosen, setChosen] = useStoredState<Record<string, T>>(key, {});
  const choose = useCallback(
    (update: T | ((previous: T) => T)) =>
      setChosen((all) => {
        const previous = Object.hasOwn(all, folder) ? all[folder] : none;
        return { ...all, [folder]: update instanceof Function ? update(previous) : update };
      }),
    [folder, none, setChosen],
  );
  return [Object.hasOwn(chosen, folder) ? chosen[folder] : none, choose] as const;
}
