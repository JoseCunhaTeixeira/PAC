import { expect, it } from "vitest";
import { erasedNote } from "./madeLine";

it("the erase note says the whole folder may go while the line's drawing is not known", () => {
  expect(erasedNote(false)).toContain("whole folder");
  expect(erasedNote(null)).toContain("whole folder");
  expect(erasedNote(true)).not.toContain("whole folder");
});
