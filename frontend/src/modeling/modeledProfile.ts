// A modeled profile on Modeling's Visualization (pac.api.routers.modeled_profiles): what erasing it takes away. What
// its section shows is shown.ts's, its shots' waves waves.ts's.

/** What erasing the profile shown takes away: its records and its shots' waves, its drawing staying
 * where it has one (`drawn`); without one, its whole folder. While that is not known (null), what
 * may go at most. */
export function erasedNote(drawn: boolean | null): string {
  if (drawn === false)
    return "It has no drawing, so only a script can model it again. This permanently erases its whole folder in data/modeling. Its runs stay in Processing.";
  return drawn
    ? "This permanently erases its records and waves from data/modeling. Its drawing stays on the Drawing page, its runs in Processing."
    : "This permanently erases its records and waves from data/modeling, its whole folder if it has no drawing. Its runs stay in Processing.";
}
