// A panel's part: PAC's card, its title and what it sets (a sentence on hover, a live read-out
// under the title), its fields in columns; `plots` where it draws (the wavelet's).

import type { ReactNode } from "react";
import { Card, Fields } from "../../components/kit";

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
