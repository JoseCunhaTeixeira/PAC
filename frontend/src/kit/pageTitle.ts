import { createContext, useContext, useEffect } from "react";

/** The app the pages below belong to, named in their browser tab; none (null) on the pages that
 * speak for PAC as a whole. */
export const TabAppContext = createContext<string | null>(null);

/** The browser tab's name: "PAC - ", the page's app (TabAppContext) if it names one, and the
 * page's. */
export function usePageTitle(name: string): void {
  const app = useContext(TabAppContext);
  useEffect(() => {
    document.title = app === null ? `PAC - ${name}` : `PAC - ${app} - ${name}`;
  }, [app, name]);
}
