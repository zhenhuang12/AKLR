const fs = require('node:fs');
const path = require('node:path');

const KERNELS = 'evidence/kernels';
const KERNEL_FILE = /^aklr\/plugins\/[\w/.-]+\/impls\/\w+\/\w+\/[0-9a-f]+\.json$/;

// The validated kernels, or the report alone when every target was simulated.
function deliveredFiles(runId, report, isSimulated) {
  if (isSimulated) return [{ path: `docs/shepherd/simulation-${runId}.md`, content: report }];
  return fs.readdirSync(KERNELS, { recursive: true, withFileTypes: true }).filter(entry => entry.isFile())
    .map(entry => {
      const file = path.join(entry.parentPath, entry.name);
      const name = path.relative(KERNELS, file);
      if (!KERNEL_FILE.test(name) || name.includes('..')) throw Error(`Not a kernel of a plugin: ${name}`);
      return { path: name, content: fs.readFileSync(file, 'utf8') };
    });
}

// A run delivers one draft. Never update an existing branch or reopen a closed PR.
module.exports = async ({ github, context, core }) => {
  const { repo, runId, sha } = context;
  const { git, pulls } = github.rest;
  const branch = `shepherd/kernel-campaign-${runId}`;
  const report = fs.readFileSync('evidence/report/report.md', 'utf8');
  const hasKernels = fs.existsSync(KERNELS);
  // What the report says of a simulated target.
  const isSimulated = !hasKernels && report.includes('simulated, no kernel');
  if (!hasKernels && !isSimulated) {
    await core.summary.addRaw('The kernels were only measured: there is nothing to deliver.').write();
    return;
  }
  const files = deliveredFiles(runId, report, isSimulated);
  const title = isSimulated
    ? `docs(shepherd): record simulated campaign ${runId}`
    : `feat(kernels): ${files.length} kernel(s) from Shepherd campaign ${runId}`;

  const existing = await pulls.list({ ...repo, head: `${repo.owner}:${branch}`, state: 'all' });
  let pr = existing.data.find(item => item.head.repo?.full_name === `${repo.owner}/${repo.repo}`);
  if (!pr) {
    const parent = await git.getCommit({ ...repo, commit_sha: sha });
    const tree = await git.createTree({
      ...repo, base_tree: parent.data.tree.sha,
      tree: files.map(file => ({ ...file, type: 'blob', mode: '100644' })),
    });
    const head = await git.getRef({ ...repo, ref: `heads/${branch}` })
      .catch(error => { if (error.status !== 404) throw error; });
    if (!head) {
      const commit = await git.createCommit({ ...repo, message: title, tree: tree.data.sha, parents: [sha] });
      await git.createRef({ ...repo, ref: `refs/heads/${branch}`, sha: commit.data.sha });
    } else {
      // Left by an attempt that ended before it opened the PR, unless someone has worked on it.
      const commit = await git.getCommit({ ...repo, commit_sha: head.data.object.sha });
      if (commit.data.tree.sha !== tree.data.sha) throw Error('The delivery branch has other work; review manually');
    }
    const run = `${context.serverUrl}/${repo.owner}/${repo.repo}/actions/runs/${runId}`;
    const why = isSimulated
      ? 'Exercise the delivery path. No kernel was optimized or validated.'
      : 'Kernels that Shepherd optimized and that `aklr validate` accepted in a clone the agent had no access to.';
    const rollback = 'Rollback: revert this commit. AKLR then serves these schemas as it does without a kernel.';
    pr = (await pulls.create({
      ...repo, title, head: branch, base: 'main', draft: true,
      body: `## Why\n\n${why} [Run ${runId}](${run}), at ${sha}.\n\n${rollback}\n\n${report}`,
    })).data;
  }
  await core.summary.addLink(`Draft #${pr.number} (${pr.state})`, pr.html_url).write();
};
