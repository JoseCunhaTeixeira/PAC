import { describe, expect, it } from "vitest";
import { appOf, pageToOpen, tabAppOf } from "./apps";

describe("the app a route belongs to", () => {
  it("is the one the page lies under", () => {
    expect(appOf("/modeling")).toBe("modeling");
    expect(appOf("/modeling/drawing")).toBe("modeling");
    expect(appOf("/modeling/visualization")).toBe("modeling");
    expect(appOf("/processing")).toBe("processing");
    expect(appOf("/processing/active")).toBe("processing");
    expect(appOf("/processing/visualization")).toBe("processing");
  });

  it("is none on the home page, nor at an address no app holds", () => {
    for (const path of ["/", "/active", "/modelingx", "/processing-old"]) expect(appOf(path)).toBeNull();
  });
});

describe("the page a switch opens", () => {
  it("is the app's last page, its query kept", () => {
    expect(pageToOpen("processing", "/processing/visualization?profile=a&run=b")).toBe("/processing/visualization?profile=a&run=b");
    expect(pageToOpen("modeling", "/modeling/visualization")).toBe("/modeling/visualization");
  });

  it("is the app's first page before any of its pages was opened", () => {
    expect(pageToOpen("processing", undefined)).toBe("/processing/active");
    expect(pageToOpen("modeling", undefined)).toBe("/modeling/drawing");
  });

  it("is never the other app's page, nor the home page, no app's", () => {
    expect(pageToOpen("modeling", "/processing/active")).toBe("/modeling/drawing");
    expect(pageToOpen("processing", "/modeling/drawing")).toBe("/processing/active");
    expect(pageToOpen("processing", "/")).toBe("/processing/active");
    expect(pageToOpen("modeling", "/")).toBe("/modeling/drawing");
    // An address kept from before the apps' pages lay under their names.
    expect(pageToOpen("processing", "/visualization?run=a")).toBe("/processing/active");
  });
});

describe("the app a page's browser tab names", () => {
  it("is the page's own", () => {
    expect(tabAppOf("/processing/visualization")).toBe("processing");
    expect(tabAppOf("/processing/active")).toBe("processing");
    expect(tabAppOf("/modeling/drawing")).toBe("modeling");
    expect(tabAppOf("/modeling/visualization")).toBe("modeling");
  });

  it("is none on the pages that speak for PAC as a whole: the home page, the AI agent", () => {
    expect(tabAppOf("/")).toBeNull();
    expect(tabAppOf("/processing/agent")).toBeNull();
  });
});
