import { createContext, useContext } from "react";
import type { SchemaAgentSettings as AgentSettings } from "../schema";

/** Whether the settings let the assistant run: a model, and where it is (a server's address, a
 * provider's key). */
export function complete(settings: AgentSettings): boolean {
  if (!settings.provider || !settings.model) return false;
  return settings.provider === "server" ? settings.base_url !== "" : settings.key_set;
}

// The settings popup, held by the app: `open` shows it over any page; `saved` counts its saves,
// for a page to read the settings again.
export interface SettingsPopup {
  open: () => void;
  saved: number;
}

export const SettingsPopupContext = createContext<SettingsPopup>({ open: () => {}, saved: 0 });

export function useSettingsPopup(): SettingsPopup {
  return useContext(SettingsPopupContext);
}
