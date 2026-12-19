// Read the Actions artifact context once, then one phase per line from execute.py.
// No repository, model or checkpoint credentials are needed here.
const fs = require("node:fs");
const path = require("node:path");
const readline = require("node:readline");

async function publish() {
  const lines = readline.createInterface({ input: process.stdin })[Symbol.asyncIterator]();
  const context = JSON.parse((await lines.next()).value);
  Object.assign(process.env, context);
  const dir = path.join(process.env.RUNNER_TEMP, "progress");
  const { default: artifacts } = await import(path.join(dir, "node_modules/@actions/artifact/lib/artifact.js"));
  for await (const phase of lines) {
    if (!/^\d+-(preparing|running|finalizing|validating)$/.test(phase)) continue;
    const name = `campaign-phase-${process.env.GITHUB_RUN_ATTEMPT}-${phase}`;
    const file = path.join(dir, name);
    try {
      fs.writeFileSync(file, name, { flag: "wx" });
      await artifacts.uploadArtifact(name, [file], dir, { retentionDays: 1 });
    } catch {
      console.warn(`::warning::Could not publish ${name}`);
    }
  }
}

publish().catch(() => {
  console.warn("::warning::Phase artifact client unavailable");
  process.exitCode = 1;
});
