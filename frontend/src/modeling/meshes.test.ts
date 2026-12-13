import { describe, expect, it } from "vitest";
import { runTitle, edgesPath, elementFinder, elementsPath, filledPaths, linePaths } from "./meshes";

// Two square elements side by side, 0 to 2 m along and 0 to 1 m down, and a slanted one past them.
const POSITIONS_M = [
  [0, 0],
  [1, 0],
  [2, 0],
  [0, 1],
  [1, 1],
  [2, 1],
  [3, 0],
  [4, 1],
];
const ELEMENT_NODES = [
  [0, 1, 4, 3],
  [1, 2, 5, 4],
  [2, 6, 7, 5],
];

describe("a run's mesh drawn", () => {
  it("draws each edge as a line of its own, in metres", () => {
    expect(edgesPath(POSITIONS_M, [[0, 1], [1, 4]])).toBe("M0 0L1 0M1 0L1 1");
  });

  it("draws the edges only the C-PML's elements hold apart from the others", () => {
    const lines = { positions_m: POSITIONS_M, plain_edges: [[0, 1]], absorbing_edges: [[2, 6]] };
    expect(linePaths(lines)).toEqual({ plain: "M0 0L1 0", absorbing: "M2 0L3 0" });
  });

  it("outlines the elements asked for, each closed", () => {
    expect(elementsPath(POSITIONS_M, ELEMENT_NODES, [1, 0])).toBe("M1 0L2 0L2 1L1 1ZM0 0L1 0L1 1L0 1Z");
    expect(elementsPath(POSITIONS_M, ELEMENT_NODES, [])).toBe("");
  });

  it("fills the elements a path a colour, in the order each colour first comes", () => {
    const colors = ["blue", "red", "blue"];
    expect(filledPaths(POSITIONS_M, ELEMENT_NODES, (element) => colors[element])).toEqual([
      { color: "blue", d: "M0 0L1 0L1 1L0 1ZM2 0L3 0L4 1L2 1Z" },
      { color: "red", d: "M1 0L2 0L2 1L1 1Z" },
    ]);
  });

  it("finds the element under a point: inside, on its outline, past its box but not in it, or none", () => {
    const find = elementFinder(POSITIONS_M, ELEMENT_NODES);
    expect(find([0.5, 0.5])).toBe(0);
    expect(find([1.5, 0.25])).toBe(1);
    // On the edge the first two share: the first's.
    expect(find([1, 0.5])).toBe(0);
    expect(find([3, 0.8])).toBe(2);
    // In the slanted element's box (2 to 4 m along) but under its slanted side.
    expect(find([3.8, 0.2])).toBeNull();
    expect(find([-0.1, 0.5])).toBeNull();
    expect(find([0.5, 1.5])).toBeNull();
  });
});

describe("a run's title", () => {
  it("names the shots its run makes: one, every one, those at one depth, or some", () => {
    expect(runTitle("shot03")).toBe("Shot 3");
    expect(runTitle("all_shots")).toBe("Every shot");
    expect(runTitle("shots_1.5_m_down")).toBe("The shots 1.5 m down");
    expect(runTitle("shots1_4")).toBe("Shots 1 and 4");
    expect(runTitle("shots02_05_09")).toBe("Shots 2, 5 and 9");
    expect(runTitle("other")).toBe("other");
  });
});
