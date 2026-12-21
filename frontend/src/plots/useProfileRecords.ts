import { useMemo } from "react";
import { API } from "../api";
import { useJson } from "../kit/useJson";
import { profileGeometry } from "./profile";
import type { SchemaProfile as Profile } from "../schema";

/** Profile `profile`'s records as GET /profiles/{profile} lists them: the answer (`read`), their
 * names (`files`) and its geometry from above (`geometry`: null until read). */
export function useProfileRecords(profile: string) {
  const read = useJson<Profile>(`${API}/profiles/${encodeURIComponent(profile)}`);
  const files = read.data?.records.map((record) => record.name) ?? [];
  const geometry = useMemo(() => (read.data ? profileGeometry(read.data) : null), [read.data]);
  return { read, files, geometry };
}
