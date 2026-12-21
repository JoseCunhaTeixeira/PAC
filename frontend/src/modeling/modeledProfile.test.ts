import { expect, it } from "vitest";
import { erasedNote } from "./modeledProfile";

it("the erase note says the whole folder may go while the profile's drawing is not known", () => {
  expect(erasedNote(false)).toContain("whole folder");
  expect(erasedNote(null)).toContain("whole folder");
  expect(erasedNote(true)).not.toContain("whole folder");
});
