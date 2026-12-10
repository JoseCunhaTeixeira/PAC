import { describe, expect, it } from "vitest";
import { appOf, pageToOpen, tabAppOf } from "./apps";

describe("the app a route belongs to", () => {
  it("is Modeling's under /modeling", () => {
    expect(appOf("/modeling")).toBe("modeling");
    expect(appOf("/modeling/visualization")).toBe("modeling");
  });

  it("is Processing's on every other page", () => {
    for (const path of ["/", "/active", "/passive-active", "/visualization", "/agent", "/modelingx", "/modeling-old"])
      expect(appOf(path)).toBe("processing");
  });
});

describe("the page a switch opens", () => {
  it("is the app's last page, its query kept", () => {
    expect(pageToOpen("processing", "/visualization?profile=a&run=b")).toBe("/visualization?profile=a&run=b");
    expect(pageToOpen("modeling", "/modeling/visualization")).toBe("/modeling/visualization");
  });

  it("is the app's first page before any of its pages was opened", () => {
    expect(pageToOpen("processing", undefined)).toBe("/");
    expect(pageToOpen("modeling", undefined)).toBe("/modeling");
  });

  it("is never the other app's page", () => {
    expect(pageToOpen("modeling", "/active")).toBe("/modeling");
    expect(pageToOpen("processing", "/modeling")).toBe("/");
  });
});

describe("the app a page's browser tab names", () => {
  it("is the page's own", () => {
    expect(tabAppOf("/visualization")).toBe("processing");
    expect(tabAppOf("/active")).toBe("processing");
    expect(tabAppOf("/modeling")).toBe("modeling");
    expect(tabAppOf("/modeling/visualization")).toBe("modeling");
  });

  it("is none on the pages that speak for PAC as a whole: the home page, the AI agent", () => {
    expect(tabAppOf("/")).toBeNull();
    expect(tabAppOf("/agent")).toBeNull();
  });
});
