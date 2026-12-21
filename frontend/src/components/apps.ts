// The two apps PAC holds, a switch atop the sidebar picking one: Processing (field and synthetic
// records to shear-wave velocity: the AI agent, the computing, analysing and reviewing pages) and
// Modeling (a synthetic profile drawn, its records modeled), each app's pages under its name
// (/processing/active, /modeling/drawing); the home page above them, no app's. A switch opens the
// app's last page.

export type AppName = "processing" | "modeling";
const APP_NAMES: readonly AppName[] = ["processing", "modeling"];

/** The home page, no app's. */
const HOME = "/";

/** The app the page at `path` belongs to: the one it lies under, none on the home page (or an
 * address no app holds). */
export function appOf(path: string): AppName | null {
  return APP_NAMES.find((app) => path === `/${app}` || path.startsWith(`/${app}/`)) ?? null;
}

/** The pages that speak for PAC as a whole, whose browser tab names no app: the home page, the AI
 * agent. */
const WHOLE_PAGES = [HOME, "/processing/agent"];

/** The app the browser tab of the page at `path` names: the page's own (appOf), none on the pages
 * that speak for PAC as a whole (WHOLE_PAGES). */
export function tabAppOf(path: string): AppName | null {
  return WHOLE_PAGES.includes(path) ? null : appOf(path);
}

/** Each app's first page, which a switch to it opens before any of its pages was, and its own
 * address (/processing) too: Processing's first computing page, as the home page's card of it
 * opens, and Modeling's drawing. */
export const FIRST_PAGES: Record<AppName, string> = { processing: "/processing/active", modeling: "/modeling/drawing" };

/** The page a switch to `app` opens: its last page `kept` (one of its own), else its first. */
export function pageToOpen(app: AppName, kept: string | undefined): string {
  return kept !== undefined && appOf(kept.split("?")[0]) === app ? kept : FIRST_PAGES[app];
}
