import { expect, type Page } from "@playwright/test";

// The AI agent's assistant on the backend's stored profile "shots", in active mode, as the scripted
// model (e2e/backend.py) answers it: the chat's buttons and popups, a profile started, its sets kept
// until the picks are asked. The assistant's tests and the touch tests use them.

export const START = "Take shots, active.";
// The longest a set or the profile takes to come, on a slow runner.
export const ASKED_MS = 120_000;

export const chooseButton = (page: Page) => page.getByRole("button", { name: "Choose", exact: true });
export const picksButton = (page: Page) => page.getByRole("button", { name: "Check the picks", exact: true });
export const choosing = (page: Page) => page.locator("dialog.question-dialog");
export const picking = (page: Page) => page.locator("dialog.picking-popup");
export const userMessages = (page: Page) => page.locator('[data-kind="user"]');

export async function say(page: Page, text: string) {
  const box = page.getByLabel("Your request");
  await box.fill(text);
  await box.press("Enter");
}

/** The chat, a profile started: its first set asked, the chat's button there. */
export async function started(page: Page) {
  await page.goto("/processing/agent");
  await say(page, START);
  await expect(chooseButton(page)).toBeVisible({ timeout: ASKED_MS });
}

/** Each set's first row kept until the picks are asked: each set's button, as it read. */
export async function firstRowsKept(page: Page): Promise<string[]> {
  await started(page);
  const words: string[] = [];
  while (!(await picksButton(page).isVisible())) {
    await chooseButton(page).click();
    await choosing(page).getByRole("radio").first().check();
    const button = choosing(page).locator(".question-foot").getByRole("button");
    words.push((await button.textContent()) ?? "");
    await button.click();
    await expect(userMessages(page)).toHaveCount(words.length + 1);
    await expect(chooseButton(page).or(picksButton(page))).toBeVisible({ timeout: ASKED_MS });
  }
  return words;
}

/** The picks asked, open on the choosing page. */
export async function atThePicks(page: Page) {
  await firstRowsKept(page);
  await picksButton(page).click();
  await expect(choosing(page)).toBeVisible();
}
