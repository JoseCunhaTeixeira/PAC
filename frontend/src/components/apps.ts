// The two apps PAC holds, a switch atop the sidebar picking one: Processing (field and synthetic
// records to shear-wave velocity: the home page, the AI agent, the computing, analysing and
// reviewing pages) and Modeling (a synthetic line drawn, its records made). The route says which
// is shown; a switch opens the app's last page.

export type AppName = "processing" | "modeling";

/** The app the page at `path` belongs to: Modeling's under /modeling, Processing's every other. */
export function appOf(path: string): AppName {
  return path === "/modeling" || path.startsWith("/modeling/") ? "modeling" : "processing";
}

/** The pages that speak for PAC as a whole, whose browser tab names no app: the home page, the AI
 * agent. */
const WHOLE_PAGES = ["/", "/agent"];

/** The app the browser tab of the page at `path` names: the page's own (appOf), none on the pages
 * that speak for PAC as a whole (WHOLE_PAGES). */
export function tabAppOf(path: string): AppName | null {
  return WHOLE_PAGES.includes(path) ? null : appOf(path);
}

/** Each app's first page, which a switch to it opens before any of its pages was. */
const FIRST_PAGES: Record<AppName, string> = { processing: "/", modeling: "/modeling" };

/** The page a switch to `app` opens: its last page `kept` (one of its own), else its first. */
export function pageToOpen(app: AppName, kept: string | undefined): string {
  return kept !== undefined && appOf(kept.split("?")[0]) === app ? kept : FIRST_PAGES[app];
}
