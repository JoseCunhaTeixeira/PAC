import { expect, it } from "vitest";
import { restoredAddress, sharedPlace, withChanges } from "./address";

it("sets an address's values, removes those set to null and keeps the others", () => {
  const params = new URLSearchParams("run=profile%2Frun_1&xmid=2.5&tab=dispersion");
  const next = withChanges(params, { run: "profile/run_2", xmid: null, profile: "profile" });
  expect(next.toString()).toBe("run=profile%2Frun_2&tab=dispersion&profile=profile");
  // The address given is left as it was.
  expect(params.get("xmid")).toBe("2.5");
});

it("restores a page's address with the run and window the Processing pages share", () => {
  const own = "profile=a&run=a%2Fr1&tab=petro&xmid=2.5&rec=s1.dat";
  // Another run looked at since: its run and window, the page's own values of its last run left out.
  expect(restoredAddress(own, "run=b%2Fr2&xmid=8.5").toString()).toBe("run=b%2Fr2&tab=petro&xmid=8.5");
  // The same run: its other window, the page's own values kept.
  expect(restoredAddress(own, "run=a%2Fr1").toString()).toBe("profile=a&run=a%2Fr1&tab=petro&rec=s1.dat");
  // Nothing shared yet: the page's own.
  expect(restoredAddress(own, "").toString()).toBe(own);
});

it("shares a page's run and window, an empty run too: none looked at", () => {
  expect(sharedPlace(new URLSearchParams("run=a%2Fr1&xmid=2.5&tab=petro"))).toBe("run=a%2Fr1&xmid=2.5");
  // A profile's records alone, or a run erased: the shared run emptied.
  expect(sharedPlace(new URLSearchParams("profile=a&run="))).toBe("run=");
  // An address naming no run shares nothing.
  expect(sharedPlace(new URLSearchParams("tab=petro"))).toBeNull();
});

it("keeps a page's own address where the shared place names no run", () => {
  expect(restoredAddress("profile=a&run=&rec=s1.dat", "run=").toString()).toBe("profile=a&run=&rec=s1.dat");
  expect(restoredAddress("profile=a&run=a%2Fr1&xmid=2.5", "run=").toString()).toBe("profile=a&run=a%2Fr1&xmid=2.5");
});
