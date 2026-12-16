/** How near its bottom a log still counts as at its bottom, in pixels: a new line follows. */
export const FOLLOW_MARGIN_PX = 48;

/** Whether a scrolled box shows its bottom, within `marginPx`. */
export function atBottom(
  box: { scrollTop: number; scrollHeight: number; clientHeight: number },
  marginPx = FOLLOW_MARGIN_PX,
): boolean {
  return box.scrollHeight - box.clientHeight - box.scrollTop <= marginPx;
}
