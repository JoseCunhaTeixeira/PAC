// A panel's part: PAC's card, its title and what it sets (a sentence on hover, a live read-out
// under the title), its fields in columns; `plots` where it draws (the wavelet's). A value on a
// row: its short label before its number.

import type { ReactNode } from "react";
import { Card, Fields, WarningSign } from "../../kit/kit";

export function Group({
  title,
  note,
  plots = false,
  children,
}: {
  title: ReactNode;
  /** What the part sets: a sentence (on the title's hover), or a read-out (under it). */
  note?: ReactNode;
  plots?: boolean;
  children: ReactNode;
}) {
  return (
    <Card title={title} hint={note} plots={plots} className="group">
      <Fields min={140}>{children}</Fields>
    </Card>
  );
}

/** A value on a row (a layer's, the model's): its short label, then its input. */
export function Value({ label, warning, children }: { label: ReactNode; warning?: string; children: ReactNode }) {
  return (
    <label className="value">
      <span>{label}</span>
      {children}
      {/* A caution on its value: a sign at its box's corner, its words on hover. */}
      <WarningSign warning={warning} />
    </label>
  );
}
