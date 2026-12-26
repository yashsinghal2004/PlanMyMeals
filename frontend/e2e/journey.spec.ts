import { expect, test, type Locator, type Page } from "@playwright/test";

/** Fictitious people and data only. */
async function register(page: Page, who: string, site = "") {
  await page.goto(`${site}/register`);
  await page.getByLabel(/email/i).fill(`${who}-${Date.now()}@example.com`);
  await page.getByLabel(/password/i).first().fill("fictitious-pass-1");
  await page.getByLabel(/password/i).first().press("Enter");
  await page.waitForURL((url) => !url.pathname.startsWith("/register"));
}

/** What the database holds, read through the same API the app uses. */
async function meals(page: Page): Promise<string[]> {
  const res = await page.request.get("/api/v1/meals");
  const day = (await res.json()) as { entries: { servings: number; food_name: string }[] };
  return day.entries.map((e) => `${e.servings} ${e.food_name}`);
}

async function say(page: Page, text: string) {
  const box = page.getByLabel("Message");
  await box.fill(text);
  await box.press("Enter");
}

const idle = (page: Page) => expect(page.getByRole("button", { name: "Send" })).toBeVisible();

/** Keyboard only: move focus until the control has it, as a person without a mouse would. */
async function tabTo(page: Page, target: Locator, key: "Tab" | "Shift+Tab") {
  for (let i = 0; i < 60; i++) {
    if (await target.evaluate((el) => el === document.activeElement)) return;
    await page.keyboard.press(key);
  }
  throw new Error(`not reachable with ${key}`);
}

const fits = (page: Page) => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1);

let pageErrors: string[] = [];
test.beforeEach(({ page }) => {
  pageErrors = [];
  page.on("pageerror", (e) => pageErrors.push(e.message));
});
test.afterEach(() => expect(pageErrors).toEqual([]));

test("clarify, choose by keyboard, correct, and skip", async ({ page }) => {
  await register(page, "clarify");
  await page.goto("/chat");
  await say(page, "I had two rotis and chicken for lunch.");
  await expect(page.getByRole("group", { name: "Which chicken?" })).toBeVisible();
  await idle(page);
  expect(await meals(page)).toEqual(["2 Plain Roti"]);
  await expect(page.getByTestId("saved-state").first()).toBeVisible();
  await expect(page.getByText("Answered by the offline assistant").first()).toBeVisible();

  const option = page.getByRole("button", { name: /Grilled Chicken Breast/ });
  await page.getByLabel("Message").focus();
  await tabTo(page, option, "Shift+Tab");
  await page.keyboard.press("Enter");
  await expect(page.getByText("Applied by the app (no AI)")).toBeVisible();
  await idle(page);
  expect(await meals(page)).toEqual(["2 Plain Roti", "1 Grilled Chicken Breast"]);

  await say(page, "actually it was 3 rotis");
  await expect(page.getByText(/Corrected:/)).toBeVisible();
  await idle(page);
  expect(await meals(page)).toEqual(["3 Plain Roti", "1 Grilled Chicken Breast"]);

  await say(page, "I had chicken for dinner");
  await page.getByRole("button", { name: "Skip" }).click();
  await expect(page.getByText(/didn't log anything/)).toBeVisible();
  await idle(page);
  expect(await meals(page)).toHaveLength(2);
  expect(await fits(page)).toBe(true);
});

test("a lost response is reported as unknown and the retry does not duplicate", async ({ page }) => {
  await register(page, "retry");
  await page.goto("/chat");
  // the server saves, then the response never reaches the browser
  await page.route(
    "**/api/v1/chat/stream",
    async (route) => {
      await route.fetch();
      await route.abort("connectionreset");
    },
    { times: 1 },
  );
  await say(page, "I had dal for lunch");
  await expect(page.getByText(/don't know yet whether this was saved/)).toBeVisible();
  await page.getByRole("button", { name: "Check and retry" }).click();
  await idle(page);
  await expect(page.getByText(/Dal Tadka/).first()).toBeVisible();
  expect(await meals(page)).toEqual(["1 Dal Tadka"]);
});

test("the Today page corrects and removes an entry by keyboard, and marks sample data", async ({ page }) => {
  await register(page, "today");
  await page.goto("/chat");
  await say(page, "I had dal for lunch");
  await idle(page);
  await expect(page.getByText(/Dal Tadka/).first()).toBeVisible();

  await page.goto("/dashboard");
  await expect(page.getByTestId("sample-data-note")).toBeVisible();
  const servings = page.getByLabel("Servings of Dal Tadka");
  await servings.focus();
  await servings.selectOption("2");
  await expect.poll(() => meals(page)).toEqual(["2 Dal Tadka"]);
  const remove = page.getByRole("button", { name: "Remove Dal Tadka" });
  await servings.focus();
  await tabTo(page, remove, "Tab");
  await page.keyboard.press("Enter");
  await expect.poll(() => meals(page)).toEqual([]);
  expect(await fits(page)).toBe(true);

  await page.goto("/plan");
  await expect(page.getByTestId("sample-data-note")).toBeVisible();
});

test("a model outage is announced and the meal is saved once", async ({ page }) => {
  await register(page, "outage", "http://localhost:3766");
  await page.goto("http://localhost:3766/chat");
  await say(page, "I had 2 rotis for lunch");
  await expect(page.getByText("AI unavailable: answered by the offline assistant")).toBeVisible();
  await idle(page);
  const res = await page.request.get("http://localhost:3766/api/v1/meals");
  const day = (await res.json()) as { entries: { servings: number; food_name: string }[] };
  expect(day.entries.map((e) => `${e.servings} ${e.food_name}`)).toEqual(["2 Plain Roti"]);
});

test("an unclear dinner is asked about, survives a reload, saves once, and can be retried and undone", async ({ page }) => {
  // PMM_E2E_SHOTS=1 refreshes the screenshots in docs/images (fictional account, no AI model)
  const shot = async (name: string) => {
    if (!process.env.PMM_E2E_SHOTS) return;
    await page.screenshot({ path: `../docs/images/${name}-${test.info().project.name}.png` });
  };
  await register(page, "daal");
  await page.goto("/chat");
  await say(page, "chawal and daal for dinner");
  const rice = page.getByRole("group", { name: "Which chawal?" });
  await expect(rice).toBeVisible();
  await idle(page);
  expect(await meals(page)).toEqual([]);

  await page.reload(); // the unanswered question comes back with its buttons
  await expect(rice).toBeVisible();
  await rice.getByRole("button", { name: /Steamed Rice/ }).click();
  const dal = page.getByRole("group", { name: "Which daal?" });
  await expect(dal.getByRole("button", { name: /Dal Makhani/ })).toBeVisible();
  await idle(page);
  await shot("clarify");
  await dal.getByRole("button", { name: /Dal Tadka/ }).click();
  await idle(page);
  const both = ["1 Steamed Rice", "1 Dal Tadka"];
  await expect.poll(() => meals(page)).toEqual(both);
  await shot("saved");

  await page.reload();
  await expect(page.getByText(/Dal Tadka/).first()).toBeVisible();
  await expect(page.getByRole("group")).toHaveCount(0); // answered: nothing to press twice
  expect(await meals(page)).toEqual(both);

  await page.route(
    "**/api/v1/chat/stream",
    async (route) => {
      await route.fetch();
      await route.abort("connectionreset");
    },
    { times: 1 },
  );
  await say(page, "I had 1 banana for a snack");
  await page.getByRole("button", { name: "Check and retry" }).click();
  await idle(page);
  await expect.poll(() => meals(page)).toEqual([...both, "1 Banana"]);

  await say(page, "undo that");
  await idle(page);
  await expect.poll(() => meals(page)).toEqual(both);
  expect(await fits(page)).toBe(true);
});
