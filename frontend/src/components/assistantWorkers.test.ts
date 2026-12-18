import { expect, test } from "vitest";
import { Refused } from "../api";
import { memoryWarning, workerCountOf, workerReasonOf } from "./assistantWorkers";

test("a whole number of workers up to the cores PAC may use is read", () => {
  expect(workerCountOf(" 6 ", 12)).toEqual({ count: 6 });
  expect(workerCountOf("12", 12)).toEqual({ count: 12 });
  // The cores PAC may use not known yet: no top.
  expect(workerCountOf("64", undefined)).toEqual({ count: 64 });
});

test("what is not a whole number from 1 to the cores is said", () => {
  for (const text of ["", "0", "2.5", "two", "-3"]) expect(workerCountOf(text, 12)).toEqual({ reason: "A whole number from 1 to 12" });
  expect(workerCountOf("13", 12)).toEqual({ reason: "At most 12, the cores PAC may use" });
  expect(workerCountOf("0", undefined)).toEqual({ reason: "A whole number, 1 or more" });
});

test("over what half the memory holds, a caution; none where not known", () => {
  expect(memoryWarning(5, 4)).toBe("Over what the memory holds\nHalf the memory PAC may use holds 4 workers at 1 GB each: a job may run out of it.");
  expect(memoryWarning(4, 4)).toBeUndefined();
  expect(memoryWarning(64, null)).toBeUndefined();
});

test("the server's refusal of the workers said at their field", () => {
  const refused = new Refused(422, [{ loc: ["body", "worker_count"], msg: "Input should be greater than 0" }]);

  expect(workerReasonOf(refused)).toBe("Input should be greater than 0");
  expect(workerReasonOf(new Error("Failed to fetch"))).toBe("Failed to fetch");
});
