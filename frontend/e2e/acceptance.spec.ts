import fs from "node:fs";
import path from "node:path";
import { expect, test } from "@playwright/test";

const SCREENSHOT_DIR = path.resolve(__dirname, "..", "..", "docs", "screenshots");

test.beforeAll(() => {
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
});

const CANONICAL_BUTTONS = [
  /A · Simple Fact/i,
  /B · Tool Math/i,
  /C · Private KB/i,
  /D · Code Reasoning/i,
  /E · High-Risk Domain/i,
  /F · Vision Prompt/i,
];

test.describe("NeuroRoute Phase 3B Local Browser Acceptance (MOCK mode)", () => {
  test("Playground: disclaimer, 6 canonical queries, React Flow graph, node detail, replay", async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });

    await page.goto("/");
    await expect(
      page.getByText("Experimental demo — not medical, legal, or financial advice."),
    ).toBeVisible();
    await expect(page.getByText(/Mode:\s*MOCK/i)).toBeVisible();
    await expect(page.getByRole("button", { name: /Retrain/i })).toHaveCount(0);

    // Submit all 6 canonical examples (train/val-safe fixtures only)
    for (let i = 0; i < CANONICAL_BUTTONS.length; i++) {
      await page.getByRole("button", { name: CANONICAL_BUTTONS[i] }).click();
      await expect(page.getByText(/Estimated correctness score/i)).toBeVisible({ timeout: 15_000 });
      await expect(page.locator(".react-flow__node").first()).toBeVisible();
      if (i === 2) {
        // Save Playground graph screenshot on Private KB example
        await page.screenshot({
          path: path.join(SCREENSHOT_DIR, "01_playground_graph.png"),
          fullPage: true,
        });
        await page.locator(".react-flow__node").first().click();
        await expect(page.getByText(/Node Detail:/i)).toBeVisible();
        await page.screenshot({
          path: path.join(SCREENSHOT_DIR, "02_node_detail.png"),
          fullPage: true,
        });
      }
    }

    // Forced-escalation replay (works without dev flag; does not modify artifacts)
    await page.getByRole("button", { name: /Replay Forced-Escalation/i }).click();
    await expect(page.getByText(/Loaded recorded forced-escalation replay artifact/i)).toBeVisible();
    await expect(page.locator(".react-flow__node").first()).toBeVisible();
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "03_forced_escalation_replay.png"),
      fullPage: true,
    });

    expect(consoleErrors).toEqual([]);
  });

  test("Compare: 3 canonical presets, savings summary, and baseline switching", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByRole("button", { name: "Compare" }).click();

    for (const label of [/1 · Simple Fact/i, /2 · Tool Math/i, /3 · Private KB/i]) {
      await page.getByRole("button", { name: label }).click();
      await expect(page.getByText(/Savings Summary/i)).toBeVisible({ timeout: 15_000 });
    }
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "04_compare.png"),
      fullPage: true,
    });

    // Switching baseline clears stale comparison data
    await page.locator("select").selectOption("fixed_max");
    await expect(page.getByText(/No comparison yet/i)).toBeVisible();
  });

  test("Evaluation: MOCK+val banner, SKIPPED badges, charts, no test-split requests", async ({
    page,
  }) => {
    const requestedUrls: string[] = [];
    page.on("request", (req) => requestedUrls.push(req.url()));

    await page.goto("/");
    await page.getByRole("button", { name: "Evaluation" }).click();
    await expect(page.getByText(/\[MOCK \| split=val\]/i)).toBeVisible();
    await expect(page.getByText(/adaptive_tuned:\s*SKIPPED/i)).toBeVisible();
    await expect(page.getByText(/adaptive_trained:\s*SKIPPED/i)).toBeVisible();
    await expect(page.locator("img.chart-img").first()).toBeVisible();

    expect(requestedUrls.some((u) => u.includes("/api/eval/results"))).toBe(true);
    expect(requestedUrls.some((u) => u.includes("split=test") || u.includes("/api/eval/run"))).toBe(
      false,
    );

    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "05_evaluation.png"),
      fullPage: true,
    });
  });

  test("Router Lab & Runs: heuristic disclosure, no Retrain button", async ({ page }) => {
    await page.goto("/");
    await page.getByRole("button", { name: "Router Lab" }).click();
    await expect(page.getByText(/keyword heuristic, not a safety system/i)).toBeVisible();
    await expect(page.getByRole("button", { name: /Retrain/i })).toHaveCount(0);

    await page.getByRole("button", { name: "Runs" }).click();
    await expect(page.getByText(/Recent Runs/i)).toBeVisible();
  });

  test("Loading and HTTP 500 error states via request interception", async ({ page }) => {
    await page.route("**/api/eval/results", async (route) => {
      await new Promise((r) => setTimeout(r, 400));
      await route.fulfill({
        status: 500,
        contentType: "application/json",
        body: JSON.stringify({ detail: "Simulated 500 backend error" }),
      });
    });

    await page.goto("/");
    await page.getByRole("button", { name: "Evaluation" }).click();
    await expect(page.getByText(/Loading evaluation results/i)).toBeVisible();
    await expect(page.getByText(/Simulated 500 backend error/i)).toBeVisible();
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, "06_error_state.png"),
      fullPage: true,
    });
  });

  test("Responsive viewports (desktop, tablet, mobile)", async ({ page }) => {
    for (const vp of [
      { width: 1280, height: 800 },
      { width: 768, height: 1024 },
      { width: 390, height: 844 },
    ]) {
      await page.setViewportSize(vp);
      await page.goto("/");
      await expect(
        page.getByText("Experimental demo — not medical, legal, or financial advice."),
      ).toBeVisible();
      if (vp.width === 390) {
        await page.screenshot({
          path: path.join(SCREENSHOT_DIR, "07_mobile_viewport.png"),
          fullPage: true,
        });
      }
    }
  });
});
