import { useMemo } from "react";
import { API } from "../api";
import { useJson } from "../kit/useJson";
import { profileLine } from "./line";
import type { SchemaProfile as Profile } from "../schema";

/** Profile `profile`'s records as GET /profiles/{profile} lists them: the answer (`read`), their
 * names (`files`) and its line from above (`line`: null until read). */
export function useProfileRecords(profile: string) {
  const read = useJson<Profile>(`${API}/profiles/${encodeURIComponent(profile)}`);
  const files = read.data?.records.map((record) => record.name) ?? [];
  const line = useMemo(() => (read.data ? profileLine(read.data) : null), [read.data]);
  return { read, files, line };
}
