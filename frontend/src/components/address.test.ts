import { expect, it } from "vitest";
import { withChanges } from "./address";

it("sets an address's values, removes those set to null and keeps the others", () => {
  const params = new URLSearchParams("run=line%2Frun_1&xmid=2.5&tab=dispersion");
  const next = withChanges(params, { run: "line/run_2", xmid: null, profile: "line" });
  expect(next.toString()).toBe("run=line%2Frun_2&tab=dispersion&profile=line");
  // The address given is left as it was.
  expect(params.get("xmid")).toBe("2.5");
});
