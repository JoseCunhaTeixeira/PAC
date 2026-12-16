/** Brings the first wrong value within `within` into view, its field ready to be typed: a wrong
 * field, or what the server refused with no field of its own (the kit's Refusals). Whether there
 * was one. */
export function bringFirstWrong(within: ParentNode | null | undefined): boolean {
  const found = within?.querySelector<HTMLElement>('input[aria-invalid="true"], .refusals');
  if (!found) return false;
  found.scrollIntoView({ block: "center", behavior: "smooth" });
  if (found instanceof HTMLInputElement) found.focus({ preventScroll: true });
  return true;
}
