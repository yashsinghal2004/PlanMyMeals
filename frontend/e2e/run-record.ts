import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import os from "node:os";
import type { FullConfig, Reporter, TestCase, TestResult } from "@playwright/test/reporter";

/** Every browser run keeps what it ran, on what, and each outcome, in a directory of its own. */
export default class RunRecord implements Reporter {
  private readonly started = new Date();
  private readonly results: object[] = [];
  private version = "";

  onBegin(config: FullConfig) {
    this.version = config.version;
  }

  onTestEnd(test: TestCase, result: TestResult) {
    const [, project, , ...title] = test.titlePath();
    this.results.push({ project, test: title.join(" › "), status: result.status, ms: result.duration });
  }

  onEnd() {
    const git = (...args: string[]) => {
      try {
        return execFileSync("git", args, { encoding: "utf-8" }).trim();
      } catch {
        return "unknown";
      }
    };
    const inputs = ["e2e/journey.spec.ts", "e2e/serve-api.py", "playwright.config.ts", "package-lock.json"];
    const results = JSON.stringify(this.results, null, 2);
    const hash = (text: string) => createHash("sha256").update(text.replaceAll("\r\n", "\n")).digest("hex");
    const run = {
      recorded_at: this.started.toISOString(),
      git_revision: git("rev-parse", "HEAD"),
      git_dirty: git("status", "--porcelain") !== "",
      playwright: this.version,
      node: process.version,
      platform: `${os.platform()} ${os.release()}`,
      cpu_count: os.cpus().length,
      browser_channel: process.env.E2E_BROWSER_CHANNEL ?? "bundled chromium",
      model: "none: offline assistant, plus one deliberately unreachable model",
      seed: "none",
      input_sha256: Object.fromEntries(inputs.map((f) => [f, hash(readFileSync(f, "utf-8"))])),
      artifact_sha256: { "results.json": hash(results) },
    };
    const dir = `e2e-runs/${this.started.toISOString().replaceAll(/[:.]/g, "-")}`;
    mkdirSync(dir, { recursive: true });
    writeFileSync(`${dir}/results.json`, results);
    writeFileSync(`${dir}/run.json`, JSON.stringify(run, null, 2));
  }
}
