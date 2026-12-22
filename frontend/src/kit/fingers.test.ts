import { describe, expect, it } from "vitest";
import { cancelledGesture, type ClientPoint, type Finger, fingerReader, type Gesture, HOLD_MS, nextGesture } from "./fingers";

// What fingers on a plot or a control do, step by step: each step the fingers then on the element
// (a touch event's, or the hold's timer with them unchanged) at a time, with or without a tool.

const NO_TOOL = () => false;
const TOOL = () => true;
const NONE: Gesture = { kind: "none" };
const at = (id: number, x: number, y: number): Finger => ({ id, at: [x, y] as ClientPoint });

/** The gestures after each step, from none. */
function steps(list: [Finger[], number][], tool = NO_TOOL) {
  let gesture = NONE;
  return list.map(([fingers, nowMs]) => {
    const next = nextGesture(gesture, fingers, nowMs, tool);
    gesture = next.gesture;
    return next;
  });
}

describe("fingers' gestures", () => {
  it("a finger kept within 10 px for 500 ms holds", () => {
    const [landed, moved, timed] = steps([
      [[at(0, 100, 100)], 0],
      [[at(0, 109, 100)], 200],
      [[at(0, 109, 100)], HOLD_MS],
    ]);
    expect(landed.gesture.kind).toBe("pressed");
    expect(moved.gesture.kind).toBe("pressed");
    expect(timed.gesture.kind).toBe("held");
    expect(timed.happened).toEqual([{ type: "hold", at: [109, 100] }]);
  });

  it("a finger moving 11 px before 500 ms scrolls, never holds, and is not prevented", () => {
    const [, moved, timed, lifted] = steps([
      [[at(0, 100, 100)], 0],
      [[at(0, 111, 100)], 100],
      [[at(0, 111, 100)], HOLD_MS],
      [[], 600],
    ]);
    expect(moved).toEqual({ gesture: { kind: "scrolled" }, happened: [], prevent: false });
    expect(timed).toEqual({ gesture: { kind: "scrolled" }, happened: [], prevent: false });
    expect(lifted).toEqual({ gesture: NONE, happened: [], prevent: false });
  });

  it("with a tool, a finger moving 11 px drags from where it landed", () => {
    const [, moved, again, lifted] = steps(
      [
        [[at(0, 100, 100)], 0],
        [[at(0, 111, 100)], 100],
        [[at(0, 130, 100)], 150],
        [[], 200],
      ],
      TOOL,
    );
    expect(moved.gesture.kind).toBe("dragged");
    expect(moved.happened).toEqual([
      { type: "dragStart", at: [100, 100] },
      { type: "dragMove", at: [111, 100] },
    ]);
    expect(moved.prevent).toBe(true);
    expect(again.happened).toEqual([{ type: "dragMove", at: [130, 100] }]);
    expect(lifted).toEqual({ gesture: NONE, happened: [{ type: "dragEnd" }], prevent: true });
  });

  it("a second finger pinches, the drag it drops cancelled (not ended as by a lift)", () => {
    const [, , pinched, moved] = steps(
      [
        [[at(0, 100, 100)], 0],
        [[at(0, 120, 100)], 100],
        [[at(0, 120, 100), at(1, 200, 100)], 150],
        [[at(0, 110, 100), at(1, 210, 100)], 200],
      ],
      TOOL,
    );
    expect(pinched.gesture.kind).toBe("pinched");
    expect(pinched.happened).toEqual([{ type: "dragCancel" }, { type: "pinchStart" }]);
    expect(pinched.prevent).toBe(true);
    expect(moved.happened).toEqual([
      {
        type: "pinch",
        from: [
          [120, 100],
          [200, 100],
        ],
        to: [
          [110, 100],
          [210, 100],
        ],
      },
    ]);
    expect(moved.prevent).toBe(true);
  });

  it("after a hold, its moves and its lift are prevented", () => {
    const [, held, moved, lifted] = steps([
      [[at(0, 100, 100)], 0],
      [[at(0, 100, 100)], HOLD_MS],
      [[at(0, 160, 100)], 700],
      [[], 800],
    ]);
    expect(held.gesture.kind).toBe("held");
    expect(moved).toEqual({ gesture: held.gesture, happened: [{ type: "holdMove", at: [160, 100] }], prevent: true });
    expect(lifted).toEqual({ gesture: NONE, happened: [{ type: "holdEnd" }], prevent: true });
  });

  it("a tap lets the browser's click through", () => {
    const [landed, lifted] = steps([
      [[at(0, 100, 100)], 0],
      [[], 80],
    ]);
    expect(landed.prevent).toBe(false);
    expect(lifted).toEqual({ gesture: NONE, happened: [], prevent: false });
  });

  it("a finger left after a pinch does nothing until all lift, its moves prevented", () => {
    const [, , lifted, moved, timed, gone] = steps([
      [[at(0, 100, 100)], 0],
      [[at(0, 100, 100), at(1, 200, 100)], 50],
      [[at(1, 200, 100)], 300],
      [[at(1, 260, 100)], 350],
      [[at(1, 260, 100)], 300 + HOLD_MS],
      [[], 1_000],
    ]);
    expect(lifted).toEqual({ gesture: { kind: "spent" }, happened: [{ type: "pinchEnd" }], prevent: true });
    expect(moved).toEqual({ gesture: { kind: "spent" }, happened: [], prevent: true });
    expect(timed).toEqual({ gesture: { kind: "spent" }, happened: [], prevent: true });
    expect(gone.gesture).toEqual(NONE);
    expect(gone.happened).toEqual([]);
  });

  it("a finger put back after a pinch pinches again", () => {
    const [, , , again] = steps([
      [[at(0, 100, 100), at(1, 200, 100)], 0],
      [[at(0, 100, 100)], 100],
      [[at(0, 100, 100), at(2, 220, 100)], 200],
      [[at(0, 90, 100), at(2, 230, 100)], 250],
    ]);
    expect(again.happened).toEqual([
      {
        type: "pinch",
        from: [
          [100, 100],
          [220, 100],
        ],
        to: [
          [90, 100],
          [230, 100],
        ],
      },
    ]);
  });

  it("three fingers pinch by the first two", () => {
    const [landed, moved] = steps([
      [[at(0, 100, 100), at(1, 200, 100), at(2, 300, 300)], 0],
      [[at(0, 100, 100), at(1, 200, 100), at(2, 340, 300)], 50],
    ]);
    expect(landed.happened).toEqual([{ type: "pinchStart" }]);
    expect(moved.happened).toEqual([
      {
        type: "pinch",
        from: [
          [100, 100],
          [200, 100],
        ],
        to: [
          [100, 100],
          [200, 100],
        ],
      },
    ]);
  });

  it("a scroll stays the page's when a second finger lands", () => {
    const [, , second, lifted] = steps([
      [[at(0, 100, 100)], 0],
      [[at(0, 100, 140)], 100],
      [[at(0, 100, 150), at(1, 200, 150)], 150],
      [[], 300],
    ]);
    expect(second).toEqual({ gesture: { kind: "scrolled" }, happened: [], prevent: false });
    expect(lifted).toEqual({ gesture: NONE, happened: [], prevent: false });
  });

  // A finger whose element left the page lifts unseen (its touch's events go to that element alone):
  // the next finger to land finds its gesture still going.
  it("a hold whose finger lifted unseen ends as the next finger lands, which presses afresh", () => {
    const [, held, next] = steps([
      [[at(0, 100, 100)], 0],
      [[at(0, 100, 100)], HOLD_MS],
      [[at(1, 300, 300)], 2_000],
    ]);
    expect(held.gesture.kind).toBe("held");
    expect(next).toEqual({
      gesture: { kind: "pressed", id: 1, from: [300, 300], sinceMs: 2_000, tool: false },
      happened: [{ type: "holdEnd" }],
      prevent: false,
    });
  });

  it("a drag whose finger lifted unseen ends as the next finger lands, which presses afresh", () => {
    const [, dragged, next] = steps(
      [
        [[at(0, 100, 100)], 0],
        [[at(0, 120, 100)], 100],
        [[at(1, 300, 300)], 2_000],
      ],
      TOOL,
    );
    expect(dragged.gesture.kind).toBe("dragged");
    expect(next).toEqual({
      gesture: { kind: "pressed", id: 1, from: [300, 300], sinceMs: 2_000, tool: true },
      happened: [{ type: "dragEnd" }],
      prevent: false,
    });
  });

  it("a finger its tool takes at once (a section's grab) is kept from the page's scroll inside the slop too", () => {
    const movedWithin = (tool: () => boolean, atOnce: boolean) => {
      const pressed = nextGesture(NONE, [at(0, 100, 100)], 0, tool, atOnce).gesture;
      return nextGesture(pressed, [at(0, 100, 106)], 50, tool, atOnce);
    };
    expect(movedWithin(TOOL, true)).toEqual({ gesture: expect.objectContaining({ kind: "pressed" }), happened: [], prevent: true });
    // A canvas's tool (dragging past the slop, its taps the browser's click), and a finger no tool
    // takes: the page's as before.
    expect(movedWithin(TOOL, false).prevent).toBe(false);
    expect(movedWithin(NO_TOOL, true).prevent).toBe(false);
  });
});

describe("a touch event's fingers", () => {
  /** A touch event of `type` whose touches down are `down` (the browser's numbers), those landing `landing`. */
  const touchEvent = (type: string, down: number[], landing: number[] = []) => {
    const touch = (identifier: number) => ({ identifier, clientX: 10 * identifier, clientY: 5, target: null });
    return { type, touches: down.map(touch), changedTouches: landing.map(touch) } as unknown as TouchEvent;
  };

  it("numbers a touch anew each time it lands, the browser's number used again for a new one", () => {
    const read = fingerReader();
    const [first] = read(touchEvent("touchstart", [0], [0]));
    expect(read(touchEvent("touchmove", [0]))[0].id).toBe(first.id);
    // Its lift unseen (its element gone from the page), a new touch under the same number.
    const [next] = read(touchEvent("touchstart", [0], [0]));
    expect(next.id).not.toBe(first.id);
    expect(read(touchEvent("touchmove", [0]))[0].id).toBe(next.id);
    // A second finger beside it: a number of its own, the first's kept.
    const two = read(touchEvent("touchstart", [0, 1], [1]));
    expect(two[0].id).toBe(next.id);
    expect(two[1].id).not.toBe(next.id);
    expect(two[1].at).toEqual([10, 5]);
  });
});

describe("a touch the browser takes back (touchcancel: a system's gesture, a call)", () => {
  it("drops what went on: a drag ends with nothing of it kept, a hold and a pinch end", () => {
    const dropped = (gesture: Gesture) => cancelledGesture(gesture);
    expect(dropped({ kind: "dragged", id: 1 })).toEqual({ gesture: NONE, happened: [{ type: "dragCancel" }], prevent: false });
    expect(dropped({ kind: "held", id: 1 })).toEqual({ gesture: NONE, happened: [{ type: "holdEnd" }], prevent: false });
    expect(dropped({ kind: "pinched", ids: [1, 2], from: [[0, 0], [9, 9]] })).toEqual({ gesture: NONE, happened: [{ type: "pinchEnd" }], prevent: false });
    expect(dropped({ kind: "pressed", id: 1, from: [5, 5], sinceMs: 0, tool: true })).toEqual({ gesture: NONE, happened: [], prevent: false });
    expect(dropped(NONE)).toEqual({ gesture: NONE, happened: [], prevent: false });
  });
});
