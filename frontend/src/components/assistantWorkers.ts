/** The workers the assistant's jobs take, as the AI agent's settings popup shows them: their text
 * read back (workerCountOf), the caution over what the memory holds (memoryWarning), the server's
 * refusal at their field (workerReasonOf). */
import { refusalsOf } from "../api";

/** The workers `text` gives: a whole number from 1 to `most` (the cores PAC may use, as every
 * computing page's top; unknown, no top); else why it cannot be. */
export function workerCountOf(text: string, most: number | undefined): { count: number } | { reason: string } {
  const trimmed = text.trim();
  const count = Number(trimmed);
  if (!/^\d+$/.test(trimmed) || count < 1) {
    return { reason: most === undefined ? "A whole number, 1 or more" : `A whole number from 1 to ${most}` };
  }
  return most !== undefined && count > most ? { reason: `At most ${most}, the cores PAC may use` } : { count };
}

/** The caution `count` workers call for over what half the memory PAC may use holds at 1 GB each
 * (`memory`, PACo's rule's; null where not known), as a hover's tip: its title, then why. */
export function memoryWarning(count: number, memory: number | null): string | undefined {
  return memory !== null && count > memory
    ? `Over what the memory holds\nHalf the memory PAC may use holds ${memory} workers at 1 GB each: a job may run out of it.`
    : undefined;
}

/** Why the server refused the workers: its reason at their field, else what failed. */
export function workerReasonOf(error: unknown): string {
  const refusals = refusalsOf(error);
  return (refusals.find(({ place }) => place[0] === "worker_count") ?? refusals[0]).reason;
}
