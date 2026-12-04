import { test, expect } from "@playwright/test";
import path from "node:path";
import fs from "node:fs";

const SHOTS_DIR = path.resolve("docs/screenshots");

test.describe("VeriLoop Interactive Telemetry Workbench", () => {
  test("renders all 4 views with real empirical telemetry and captures 1440px + 390px screenshots", async ({ page }) => {
    fs.mkdirSync(SHOTS_DIR, { recursive: true });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/index.html", { waitUntil: "networkidle" });

    // Verify KPIs populated (not stuck on Loading...)
    await expect(page.locator("#kpi-hardened-gain")).not.toContainText("Loading");
    await expect(page.locator("#kpi-throughput")).toContainText("tok/s");
    await expect(page.locator("#waveform-svg-wrap svg")).toBeVisible();
    await expect(page.locator("#rounds-tbody tr")).toHaveCount(5);

    // Toggle channel and pass@k
    await page.click('[data-channel="kl_k3"]');
    await expect(page.locator("#waveform-svg-wrap svg")).toBeVisible();
    await page.click('[data-channel="reward_mean"]');
    await page.click('[data-k="pass@4"]');

    await page.screenshot({
      path: path.join(SHOTS_DIR, "desktop-1440.png"),
      fullPage: false,
    });

    // Tab 2: 3x2 Ablations
    await page.click("#tab-ablations");
    await expect(page.locator("#ablation-tbody tr")).toHaveCount(6);
    await page.click('[data-abl-filter="20"]');
    await expect(page.locator("#ablation-tbody tr")).toHaveCount(3);
    await page.click('[data-abl-filter="all"]');

    // Tab 3: Forensics & 31B LoRA
    await page.click("#tab-forensics");
    await expect(page.locator("#m3-module-tbody tr")).toHaveCount(7);
    await expect(page.locator("#diff-r2-box")).toContainText("rules");

    // Tab 4: Post-Mortem Monograph
    await page.click("#tab-monograph");
    await expect(page.locator("#postmortem-body")).not.toContainText("Loading technical post-mortem");

    // Return to Overview and capture 390x844 mobile screenshot
    await page.click("#tab-overview");
    await page.setViewportSize({ width: 390, height: 844 });
    await page.screenshot({
      path: path.join(SHOTS_DIR, "mobile-390.png"),
      fullPage: false,
    });
  });
});
