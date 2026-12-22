import type { ClientPoint } from "../kit/fingers";

const middle = ([a, b]: readonly [ClientPoint, ClientPoint]): ClientPoint => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const spread = ([a, b]: readonly [ClientPoint, ClientPoint]) => Math.hypot(b[0] - a[0], b[1] - a[1]);

/** How two fingers moved: their spread's growth (> 1 apart) and their middles, before and now. */
export function pinchOf(
  from: readonly [ClientPoint, ClientPoint],
  to: readonly [ClientPoint, ClientPoint],
): { factor: number; fromMid: ClientPoint; toMid: ClientPoint } {
  return { factor: spread(to) / Math.max(spread(from), 1), fromMid: middle(from), toMid: middle(to) };
}
