import { useMemo } from "react";
import { API } from "../api";
import { useJson } from "../kit/useJson";
import { lineExtent, profileLine } from "./line";
import type { SchemaProfile as Profile } from "../schema";

/** Profile `profile`'s records as GET /profiles/{profile} lists them: the answer (`read`), their
 * names (`files`), its line from above (`line`: null until read) and that line's extent. */
export function useProfileRecords(profile: string) {
  const read = useJson<Profile>(`${API}/profiles/${encodeURIComponent(profile)}`);
  const files = read.data?.records.map((record) => record.name) ?? [];
  const line = useMemo(() => (read.data ? profileLine(read.data) : null), [read.data]);
  const extent = useMemo(() => (line ? lineExtent(line) : undefined), [line]);
  return { read, files, line, extent };
}
