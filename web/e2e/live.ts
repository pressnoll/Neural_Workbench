import { test, expect } from "@playwright/test";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile, writeFile, mkdtemp, rm } from "node:fs/promises";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { existsSync } from "node:fs";

const python =
  process.env.NEURATRACE_TEST_PYTHON ||
  resolve(
    process.platform === "win32"
      ? "../.venv/Scripts/python.exe"
      : "../.venv/bin/python",
  );
function median(values: number[]) {
  const v = values.slice().sort((a, b) => a - b);
  return (v[4] + v[5]) / 2;
}
for (const name of ["mlp", "mini_gpt"]) {
  test("live edits " + name, async ({ page, request }) => {
    test.skip(
      !existsSync(python),
      "Install the Python project before running live tests",
    );
    test.setTimeout(480000);
    const dir = await mkdtemp(join(tmpdir(), "neuratrace-"));
    const file = join(dir, name + ".py");
    const original = await readFile(
      "../tests/fixtures/models/" + name + ".py",
      "utf8",
    );
    await writeFile(file, original);
    const sock = createServer();
    sock.listen(0, "127.0.0.1");
    await once(sock, "listening");
    const addr = sock.address();
    if (!addr || typeof addr === "string") throw Error("No port");
    const port = addr.port;
    sock.close();
    await once(sock, "close");
    const url = "http://127.0.0.1:" + port;
    const child = spawn(
      python,
      [
        "-m",
        "neuratrace.cli",
        "serve",
        file + ":build",
        "--port",
        String(port),
      ],
      {
        stdio: ["ignore", "ignore", "inherit"],
        env: { ...process.env, OMP_NUM_THREADS: "1" },
      },
    );
    try {
      await expect
        .poll(
          async () => {
            try {
              return (await request.get(url + "/api/state")).status();
            } catch {
              return 0;
            }
          },
          { timeout: 20000 },
        )
        .toBe(200);
      await page.goto(url);
      const total = page.locator(".summary strong");
      const base = name === "mlp" ? 948 : 44416;
      const expectCount = async (n: number) =>
        expect(total).toHaveText(n.toLocaleString("en-US"), { timeout: 60000 });
      await expectCount(base);
      await expect(page.locator("aside a.source")).toHaveAttribute(
        "href",
        /^vscode:\/\/file\//,
      );
      const elapsed: number[] = [],
        workers: number[] = [];
      const rounds = process.env.NEURATRACE_BENCH === "1" ? 10 : 1;
      for (let i = 1; i <= rounds; i++) {
        const next =
          name === "mlp"
            ? original.replace("Linear(16, 4)", "Linear(16, " + (4 + i) + ")")
            : original.replace(
                "Linear(32, 128,",
                "Linear(32, " + (128 + i) + ",",
              );
        const expected = (base + i * (name === "mlp" ? 17 : 32)).toLocaleString(
          "en-US",
        );
        const start = Date.now();
        await writeFile(file, next);
        await page.waitForFunction(
          (count) =>
            document.querySelector(".summary strong")?.textContent === count,
          expected,
          { timeout: 65000 },
        );
        elapsed.push(Date.now() - start);
        workers.push(
          (await (await request.get(url + "/api/state")).json()).duration_ms,
        );
        console.log(name, i, elapsed.at(-1), workers.at(-1));
      }
      if (rounds === 10)
        console.log(
          name,
          "median",
          median(elapsed),
          "max",
          Math.max(...elapsed),
          "runner median",
          median(workers),
        );
      if (name === "mlp") {
        await writeFile(
          file,
          original.replace("Linear(16, 4)", "Linear(30, 4)"),
        );
        await expect(page.locator(".dxBar")).toContainText("expected 30", {
          timeout: 60000,
        });
        await page
          .getByRole("button", { name: "Inspect partial result" })
          .click();
        await expect(page.locator(".failed")).toHaveAttribute("data-path", "4");
        await page.getByRole("button", { name: "Last good model" }).click();
        await expectCount(base + rounds * 17);
      }
      await writeFile(file, "def build(\n");
      await expect(page.locator(".dxBar")).toContainText("SyntaxError", {
        timeout: 60000,
      });
      await expect(page.locator("#workspace")).toHaveClass(/stale/);
      await expectCount(base + rounds * (name === "mlp" ? 17 : 32));
      await writeFile(file, original);
      await expectCount(base);
      await expect(page.locator(".dxBar")).toHaveCount(0);
    } finally {
      if (child.exitCode === null && child.signalCode === null) {
        const done = once(child, "exit");
        child.kill();
        await done;
      }
      await rm(dir, { recursive: true, force: true });
    }
  });
}

test("SDK snapshot survives Python exit and works offline", async ({
  page,
}) => {
  test.skip(!existsSync(python), "Requires installed package");
  test.setTimeout(90000);
  const dir = await mkdtemp(join(tmpdir(), "nt snapshot "));
  try {
    const script = `
import tempfile, sys, torch
import neuratrace as nt
from unittest.mock import patch
tempfile.tempdir = sys.argv[1]
model = torch.nn.Sequential(torch.nn.Linear(3, 7), torch.nn.ReLU())
with patch("webbrowser.open_new_tab", return_value=False):
    for width in (3, 2):
        print(nt.inspect(model, torch.zeros(2, width), browser=True, delivery="snapshot").viewer_url)
`;
    const child = spawn(python, ["-c", script, dir], {
      stdio: ["ignore", "pipe", "inherit"],
    });
    let output = "";
    child.stdout.on("data", (chunk) => {
      output += chunk.toString();
    });
    expect((await once(child, "close"))[0]).toBe(0);
    const [ok, error] = output.trim().split(/\r?\n/);
    const requests: string[] = [];
    page.on("request", (req) => {
      if (/^https?:/.test(req.url())) requests.push(req.url());
    });
    await page.context().setOffline(true);
    await page.goto(ok);
    await expect(page.locator(".liveStatus")).toHaveCount(0);
    await expect(page.locator('[data-path="0"]')).toBeVisible();
    await page.locator('[data-path="0"]').click();
    await page.getByLabel("Switch theme").click();
    await expect(page.locator(".app.dark")).toBeVisible();
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto(error);
    await expect(page.locator(".liveStatus")).toHaveText("Error");
    await expect(page.locator('[data-path="0"]')).toBeVisible();
    await page.getByText("See details").click();
    await expect(page.getByLabel("Input comparison")).toContainText(
      "1 missing feature",
    );
    expect(requests).toEqual([]);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("training checks expose missing weights and locate the affected layer", async ({
  page,
}) => {
  test.skip(!existsSync(python), "Requires installed package");
  test.setTimeout(90000);
  const dir = await mkdtemp(join(tmpdir(), "nt-checks-"));
  try {
    const script = `
import tempfile, sys, torch
import neuratrace as nt
from unittest.mock import patch
tempfile.tempdir = sys.argv[1]
m = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2, bias=False))
with patch("webbrowser.open_new_tab", return_value=False):
    for params in (m[0].parameters(), m.parameters()):
        opt = torch.optim.SGD(params, lr=0.1)
        r = nt.validate(m,torch.ones(2,3),torch.tensor([0,0]),torch.nn.CrossEntropyLoss(),opt,dry_run=True,browser=True,delivery="snapshot")
        print(r.viewer_url)
`;
    const child = spawn(python, ["-c", script, dir], {
      stdio: ["ignore", "pipe", "inherit"],
    });
    let output = "";
    child.stdout.on("data", (chunk) => {
      output += chunk.toString();
    });
    expect((await once(child, "close"))[0]).toBe(0);
    const [error, ok] = output.trim().split(/\r?\n/);
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto(error);
    await expect(page.locator(".pfBody")).toContainText(
      "absent from the optimizer",
    );
    await page.locator('[data-path="0"]').click();
    await page.getByRole("button", { name: "Locate 1" }).click();
    await expect(page.locator('[data-path="1"].failed')).toHaveAttribute(
      "aria-selected",
      "true",
    );
    await expect(page.locator(".layerIssues")).toContainText(
      "cannot update it",
    );
    await page.getByRole("button", { name: "2D", exact: true }).click();
    await expect(page.locator(".layerTile[aria-pressed=true]")).toHaveAttribute(
      "data-path",
      "1",
    );
    await page.getByRole("button", { name: "3D", exact: true }).click();
    await expect(
      page.locator(".vTrack button[aria-pressed=true]"),
    ).toHaveAttribute("data-path", "1");
    await page.goto(ok);
    await page.locator(".preflight summary").click();
    await expect(page.locator(".pfBody")).toContainText("Step · Passed");
    await page.setViewportSize({ width: 390, height: 800 });
    await expect(page.locator(".pfBody")).toBeVisible();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(390);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("local workspace survives Python exits, fixes and tab closure", async ({
  page,
  request,
}) => {
  test.skip(!existsSync(python), "Requires installed package");
  test.setTimeout(180000);
  const dir = await mkdtemp(join(tmpdir(), "nt-workspace-"));
  const run = async (width: number) => {
    const child = spawn(
      python,
      [
        "-c",
        `
import webbrowser
import torch, neuratrace as nt
from neuratrace import workspace
if ${width} == 0:
    workspace.command(workspace.directory(), "stop")
else:
    opened = []
    webbrowser.open_new_tab = lambda url: opened.append(url) or True
    m = torch.nn.Sequential(torch.nn.Linear(3,2), torch.nn.ReLU())
    r = nt.inspect(m,torch.ones(1,${width}),browser=True)
    print(r.viewer_url, len(opened))
`,
      ],
      {
        cwd: dir,
        env: { ...process.env, DISPLAY: ":1", NEURATRACE_WORKSPACE_DIR: dir },
      },
    );
    let out = "",
      err = "";
    child.stdout.on("data", (c) => (out += c));
    child.stderr.on("data", (c) => (err += c));
    expect((await once(child, "close"))[0], err).toBe(0);
    return out.trim().split(" ");
  };
  try {
    const [url, opened] = await run(3);
    expect(opened).toBe("1");
    expect(url).toMatch(/^http:\/\/127\.0\.0\.1:/);
    expect((await request.get(new URL("/wrong/", url).href)).status()).toBe(
      404,
    );
    await page.goto(url);
    const status = page.locator(".liveStatus");
    await expect(status).toHaveText("Live");
    await page.getByLabel("Switch theme").click();
    await page.getByRole("button", { name: "3D", exact: true }).click();
    expect(await run(4)).toEqual([url, "0"]);
    await expect(status).toHaveText("Error");
    await expect(page.locator(".volumes")).toBeVisible();
    expect(await run(3)).toEqual([url, "0"]);
    await expect(status).toHaveText("Live");
    await expect(page.locator(".app.dark")).toBeVisible();
    await page.close();
    expect(await run(3)).toEqual([url, "1"]);
  } finally {
    await run(0);
    await rm(dir, { recursive: true, force: true });
  }
});
