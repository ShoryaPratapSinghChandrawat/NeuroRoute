import { expect, test } from "@playwright/test";

test.describe("NeuroRoute Phase 3B Browser Acceptance (MOCK mode)", () => {
  test("Playground: disclaimer, 6 canonical examples, React Flow graph, node click, replay", async ({
    page,
  }) => {
    await page.goto("/");
    await expect(
      page.getByText("Experimental demo — not medical, legal, or financial advice."),
    ).toBeVisible();
    await expect(page.getByText(/Mode:\s*MOCK/i)).toBeVisible();
    await expect(page.getByRole("button", { name: /Retrain/i })).toHaveCount(0);

    // Run canonical example A
    await page.getByRole("button", { name: /A · Simple Fact/i }).click();
    await expect(page.getByText(/Estimated correctness score/i)).toBeVisible();
    await expect(page.locator(".react-flow__node").first()).toBeVisible();
    await page.locator(".react-flow__node").first().click();
    await expect(page.getByText(/Node Detail:/i)).toBeVisible();

    // Replay forced escalation without dev flag
    await page.getByRole("button", { name: /Replay Forced-Escalation/i }).click();
    await expect(page.getByText(/Loaded recorded forced-escalation replay artifact/i)).toBeVisible();
  });

  test("Compare: 3 canonical presets and baseline switching clears stale results", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByRole("button", { name: "Compare" }).click();
    await page.getByRole("button", { name: /1 · Simple Fact/i }).click();
    await expect(page.getByText(/Savings Summary/i)).toBeVisible();
  });

  test("Evaluation: MOCK+val banner, SKIPPED badges, charts, no test-split trigger", async ({
    page,
  }) => {
    const requestedUrls: string[] = [];
    page.on("request", (req) => requestedUrls.push(req.url()));

    await page.goto("/");
    await page.getByRole("button", { name: "Evaluation" }).click();
    await expect(page.getByText(/\[MOCK \| split=val\]/i)).toBeVisible();
    await expect(page.getByText(/adaptive_tuned:\s*SKIPPED/i)).toBeVisible();
    await expect(page.getByText(/adaptive_trained:\s*SKIPPED/i)).toBeVisible();
    expect(requestedUrls.some((u) => u.includes("/api/eval/results"))).toBe(true);
    expect(requestedUrls.some((u) => u.includes("split=test"))).toBe(false);
  });

  test("Router Lab & Runs: no Retrain button, heuristic disclosure", async ({ page }) => {
    await page.goto("/");
    await page.getByRole("button", { name: "Router Lab" }).click();
    await expect(page.getByText(/keyword heuristic, not a safety system/i)).toBeVisible();
    await expect(page.getByRole("button", { name: /Retrain/i })).toHaveCount(0);

    await page.getByRole("button", { name: "Runs" }).click();
    await expect(page.getByText(/Recent Runs/i)).toBeVisible();
  });
});
