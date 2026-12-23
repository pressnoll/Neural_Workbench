import { test, expect, type Page } from "@playwright/test";
async function load(page: Page, id: string) {
  await page.goto("/");
  await expect(
    page.getByRole("heading", { level: 1, name: "GrainNet" }),
  ).toBeVisible();
  await page.getByLabel("Model", { exact: true }).selectOption(id);
  await expect(page.getByLabel("Model", { exact: true })).toHaveValue(id);
}
test("inspect the repeated model and locate a failed layer", async ({
  page,
}) => {
  await load(page, "mini_gpt");
  const group = page.getByRole("button", {
    name: "Show 4 repeats of blocks.0",
  });
  await expect(group).toBeVisible();
  await page.screenshot({ path: "e2e/screenshots/mini-collapsed.png" });
  await group.click();
  await expect(page.locator('[data-path^="blocks."]')).toHaveCount(4);
  await page
    .getByRole("button", { name: "Expand blocks.0", exact: true })
    .click();
  await page.locator('[data-path="blocks.0.qkv"]').click();
  await expect(page.locator("aside")).toContainText("weight");
  await page.screenshot({ path: "e2e/screenshots/mini-expanded.png" });
  await page.getByRole("searchbox").fill("gelu");
  await expect(page.getByText("1/4")).toBeVisible();
  await page.getByRole("button", { name: "Next match" }).click();
  await expect(page.locator("aside")).toContainText("blocks.1.ff.2");
  await page.getByLabel("Model", { exact: true }).selectOption("bug_shape");
  await expect(page.locator(".failed")).toHaveAttribute("data-path", "1");
  await expect(page.locator(".dxBar")).toContainText("expected 30");
  const inspector = page.getByRole("dialog", { name: "Error inspector" });
  await expect(inspector).toBeHidden();
  await page.getByRole("button", { name: "See details" }).click();
  await expect(inspector).toContainText("Input dimension mismatch");
  await expect(inspector).toContainText("What went wrong");
  await expect(inspector).toContainText("Execution trace");
  await page.keyboard.press("Escape");
  await expect(inspector).toBeHidden();
  await page.screenshot({ path: "e2e/screenshots/shape-error.png" });
});
test("large model stays windowed", async ({ page }) => {
  await load(page, "llama");
  await expect(
    page.getByText("23,572,403,200", { exact: true }).first(),
  ).toBeVisible();
  const inside = page.locator(".outline *");
  console.log("First render element count:", await inside.count());
  expect(await inside.count()).toBeLessThan(300);
  await page.getByRole("button", { name: "Expand all" }).click();
  const tree = page.getByRole("tree");
  await tree.focus();
  await page.keyboard.press("End");
  await page.keyboard.press("Enter");
  await expect(page.locator("aside")).toContainText("lm_head");
  expect(await inside.count()).toBeLessThan(300);
});
test("JSON import and keyboard navigation", async ({ page }) => {
  await load(page, "mlp");
  const file = page.locator("input[type=file]");
  await file.setInputFiles("src/fixtures/mini_gpt.json");
  await expect(
    page.getByRole("heading", { name: "mini_gpt.json" }),
  ).toBeVisible();
  await page.getByRole("tree").focus();
  for (const key of [
    "ArrowDown",
    "ArrowDown",
    "ArrowLeft",
    "ArrowRight",
    "ArrowDown",
    "ArrowRight",
    "Enter",
  ])
    await page.keyboard.press(key);
  await expect(page.locator("aside")).toContainText("blocks.0");
  await file.setInputFiles("package.json");
  await expect(page.getByRole("alert")).toContainText("Could not open");
  await expect(
    page.getByRole("heading", { name: "mini_gpt.json" }),
  ).toBeVisible();
});
test("narrow screens and local warnings", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await load(page, "bug_broadcast");
  await page.getByRole("button", { name: "Inspector", exact: true }).click();
  await expect(page.locator("aside")).toContainText("bug_broadcast.py:9");
  await page.getByLabel("Close inspector").click();
  await page.getByLabel("Model", { exact: true }).selectOption("mini_gpt");
  await page.getByLabel("Switch theme").click();
  await expect(page.locator(".app")).toHaveClass(/dark/);
  await expect(
    page.getByRole("button", { name: "Show 4 repeats of blocks.0" }),
  ).toBeVisible();
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await page.screenshot({ path: "test-results/mobile.png" });
});

import { readFileSync } from "node:fs";
const grain = JSON.parse(readFileSync("src/fixtures/grain_net.json", "utf8"));
const failure = JSON.parse(readFileSync("src/fixtures/bug_shape.json", "utf8"));

for (const fails of [false, true]) {
  test(
    "first inspection exits to " +
      (fails ? "diagnostics" : "results and quiet reinspection"),
    async ({ page }) => {
      test.setTimeout(90000);
      await page.emulateMedia({ reducedMotion: "reduce" });
      // Serve the same live marker as the Python server.
      await page.route("/", async (route) => {
        const response = await route.fetch();
        await route.fulfill({
          response,
          body: (await response.text()).replace(
            "<head>",
            '<head><meta name="neuratrace-live" content="1">',
          ),
        });
      });
      if (fails)
        await page.addInitScript(() => {
          HTMLCanvasElement.prototype.getContext = () => null;
        });
      let send: (data: string) => void;
      const run = {
        status: "running",
        name: "custom_model.py",
        revision: 1,
        last_good: null,
        result: null,
      };
      await page.routeWebSocket("**/ws", (ws) => {
        send = (data) => ws.send(data);
        send(JSON.stringify(run));
      });
      await page.goto("/");
      await expect(page.locator(".scanView h1")).toHaveText("custom_model.py");
      await expect(page.locator("header")).not.toContainText("custom_model.py");
      await expect(page.locator(".scanView button")).toHaveCount(0);
      await page.getByRole("button", { name: "Switch theme" }).click();
      await expect(page.locator(".app")).toHaveClass(/dark/);
      if (fails) {
        await expect(page.locator(".fallback")).toBeVisible();
        send!(JSON.stringify({ ...run, status: "error", result: failure }));
        await expect(page.locator(".dxBar")).toContainText(
          "Input dimension mismatch",
        );
      } else {
        const webgl = await page.evaluate(
          () => !!document.createElement("canvas").getContext("webgl2"),
        );
        await expect(
          page.locator(webgl ? ".scanView canvas" : ".scanView .fallback"),
        ).toBeVisible({ timeout: 45000 });
        send!(
          JSON.stringify({
            ...run,
            status: "ok",
            result: grain,
            last_good: grain,
          }),
        );
        await expect(page.locator("#workspace")).toBeVisible();
        send!(
          JSON.stringify({
            ...run,
            revision: 2,
            result: grain,
            last_good: grain,
          }),
        );
        await expect(page.locator(".liveStatus")).toHaveText("Inspecting…");
        await expect(page.locator("#workspace")).toBeVisible();
      }
      await expect(page.locator(".scanView")).toHaveCount(0);
    },
  );
}

test("shared model selection across architecture, 2D and 3D", async ({
  page,
}) => {
  await load(page, "mini_gpt");
  const mode = (name: string) =>
    page.getByRole("button", { name, exact: true }).click();
  await mode("2D");
  await page.getByRole("searchbox").fill("blocks.1.ff.2");
  const selected = page.locator('[data-path="blocks.1.ff.2"]');
  await expect(selected).toHaveAttribute("aria-pressed", "true");
  await mode("3D");
  await expect(selected).toHaveAttribute("aria-pressed", "true");
  const canvas = page.locator(".volumes canvas");
  const detail = page.getByLabel("Layer details");
  const scene = page.locator(".volumes");
  const rect = (await canvas.boundingBox())!;
  await selected.click();
  await expect(detail).toContainText("blocks.1.ff.2");
  await expect(scene).toHaveAttribute("data-orbit", "true");
  await page.keyboard.press("s");
  await expect(scene).toHaveAttribute("data-orbit", "false");
  await mode("Back to 3D ×");
  await expect(detail).toBeHidden();
  await mode("Reset camera");
  const old = await canvas.screenshot();
  await expect(
    page.getByRole("button", { name: /^(Pause|Play flow)$/ }),
  ).toHaveCount(0);
  await expect(page.getByLabel("Flow speed")).toBeVisible();
  await expect
    .poll(async () => (await canvas.screenshot()).equals(old))
    .toBe(false);
  await page.mouse.move(rect.x + 10, rect.y + 10);
  await page.mouse.down();
  await page.mouse.move(rect.x + 130, rect.y + 40);
  await page.mouse.up();
  await expect(scene).toHaveAttribute("data-orbit", "true");
  await page.keyboard.press("s");
  expect((await canvas.screenshot()).equals(old)).toBe(false);
  await mode("Layer labels");
  await mode("Tensor shapes");
  await expect(
    page.getByRole("button", { name: "Layer labels" }),
  ).toHaveAttribute("title", "Layer labels · Tensor shapes");
  await mode("Inspect");
  await page.keyboard.press("Escape");
  await expect(detail).toBeHidden();
  await mode("Architecture");
  await expect(selected).toHaveAttribute("aria-selected", "true");
  await expect(page.locator("aside")).toContainText("blocks.1.ff.2");
});
