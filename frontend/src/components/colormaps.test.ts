import { describe, expect, it } from "vitest";
import { cividis } from "./colormaps";

describe("cividis, the colour map of a Vs section", () => {
  it("runs from its table's first colour to its last", () => {
    expect(cividis(0)).toEqual([0, 34, 78]);
    expect(cividis(1)).toEqual([254, 232, 56]);
  });

  it("holds its ends beyond them", () => {
    expect(cividis(-1)).toEqual(cividis(0));
    expect(cividis(2)).toEqual(cividis(1));
  });
});
