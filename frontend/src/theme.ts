import { createContext, useContext } from "react";
import { readStored, writeStored } from "./kit/stored";
import type { SchemaStatus as Status } from "./schema";

export type Theme = "light" | "dark";

// The theme chosen, kept for every visit.
const THEME_KEY = "pac.theme";

export function getInitialTheme(): Theme {
  const stored = readStored<unknown>(THEME_KEY, "local");
  if (stored === "light" || stored === "dark") return stored;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function applyTheme(theme: Theme) {
  document.documentElement.setAttribute("data-theme", theme);
  writeStored(THEME_KEY, theme, "local");
}

export const ThemeContext = createContext<Theme>("light");

export function useTheme(): Theme {
  return useContext(ThemeContext);
}

/** The page's colours a canvas draws with: index.css's tokens. */
export interface Tokens {
  text: string;
  textMuted: string;
  surface: string;
  surfaceHover: string;
  borderStrong: string;
  accent: string;
  ok: string;
  note: string;
  warn: string;
  bad: string;
  none: string;
  blue: string;
}

const TOKEN_NAMES: Record<keyof Tokens, string> = {
  text: "--text",
  textMuted: "--text-muted",
  surface: "--surface",
  surfaceHover: "--surface-hover",
  borderStrong: "--border-strong",
  accent: "--accent",
  ok: "--ok",
  note: "--note",
  warn: "--warn",
  bad: "--bad",
  none: "--none",
  blue: "--blue",
};
const TOKENS_READ: Partial<Record<Theme, Tokens>> = {};

/** Each state's token, a unit's and its parts' (the badges', the rails', the plots'): within
 * limits green, beyond them orange (a warning), refused and failed red (errors), picked by hand
 * indigo, none grey. A row of Checks says its level so too, information in yellow (viz.css). */
export const STATE_TOKENS = {
  pass: "ok",
  beyond: "warn",
  refused: "bad",
  failed: "bad",
  hand: "accent",
  none: "none",
} as const satisfies Record<Status, keyof Tokens>;

/** `theme`'s tokens, as the page computes them (a canvas cannot take a CSS variable), read once:
 * a token changed in the CSS changes every plot, a badge and the plot beside it one colour. Read
 * on an element of that theme, whatever the page's: a canvas may draw before the page switches. */
export function tokens(theme: Theme): Tokens {
  const known = TOKENS_READ[theme];
  if (known) return known;
  const probe = document.createElement("div");
  probe.dataset.theme = theme;
  probe.hidden = true;
  document.body.append(probe);
  const style = getComputedStyle(probe);
  const read = Object.fromEntries(
    Object.entries(TOKEN_NAMES).map(([key, name]) => [key, style.getPropertyValue(name).trim()]),
  ) as Record<keyof Tokens, string>;
  probe.remove();
  // Kept once the page's CSS gives them all: read before it loads, read again.
  if (Object.values(read).every(Boolean)) TOKENS_READ[theme] = read;
  return read;
}

/** A hex colour's red, green and blue (0-255): written "#5a5a60", or "#fff" as the built page's
 * CSS shortens it; null for a colour written otherwise. */
export function hexChannels(hex: string): [number, number, number] | null {
  const digits = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(hex)?.[1];
  if (!digits) return null;
  const value = parseInt(digits.length === 3 ? [...digits].map((digit) => digit + digit).join("") : digits, 16);
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

/** A hex colour ("#5a5a60", "#fff") at opacity `alpha`; black for a token not read yet (""). */
export function withAlpha(hex: string, alpha: number): string {
  const [red, green, blue] = hexChannels(hex) ?? [0, 0, 0];
  return `rgba(${red}, ${green}, ${blue}, ${alpha})`;
}

// A plot's furniture: its axes' lines its own (the CSS has none), its ticks and labels in the
// page's muted text, its titles in its text, a plot of lines' grid faint under them. A section's
// depths the data do not inform: veiled in the card's surface, below a line in the page's warn.
export function canvasPalette(theme: Theme) {
  const page = tokens(theme);
  return {
    axis: theme === "dark" ? "#5c6778" : "#a3abb8",
    tick: page.textMuted,
    title: page.text,
    grid: theme === "dark" ? "#2a2c31" : "#eeeef0",
    veil: withAlpha(page.surface, 0.62),
    informed: page.warn,
  };
}

// The page's font (index.css), Inter as PAC ships it, so that a plot's text reads as the page's.
export const FONT_FAMILY = '"Inter Variable", sans-serif';

/** The canvas font at `size` px (and `weight`), in the page's family. */
export function canvasFont(size: number, weight = 400): string {
  return `${weight} ${size}px ${FONT_FAMILY}`;
}

// Every plot's text (ticks, axes, colour bars, lanes) at one size: the pages' small text
// (index.css's --fs-small, 0.82rem of 15px).
export const CANVAS_FONT = canvasFont(12);
