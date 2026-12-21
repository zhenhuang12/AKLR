const fs = require('node:fs');

// A run can deliver one report. Never update an existing branch or reopen a closed PR.
module.exports = async ({ github, context, core }) => {
  const { repo, runId, sha } = context;
  const branch = `shepherd/simulation-${runId}`;
  const path = `docs/shepherd/simulation-${runId}.md`;
  const report = fs.readFileSync('evidence/report.md', 'utf8');
  const title = `docs(shepherd): record simulated campaign ${runId}`;
  const { git, pulls, repos } = github.rest;
  const existing = await pulls.list({ ...repo, head: `${repo.owner}:${branch}`, state: 'all' });
  let pr = existing.data.find(item => item.head.repo?.full_name === `${repo.owner}/${repo.repo}`);
  if (!pr) {
    const base = await git.getRef({ ...repo, ref: 'heads/main' });
    if (base.data.object.sha !== sha) throw Error('main changed since preflight; start a new campaign');
    const head = await git.getRef({ ...repo, ref: `heads/${branch}` })
      .catch(error => { if (error.status !== 404) throw error; });
    if (!head) {
      const parent = await git.getCommit({ ...repo, commit_sha: sha });
      const tree = await git.createTree({
        ...repo, base_tree: parent.data.tree.sha,
        tree: [{ path, type: 'blob', mode: '100644', content: report }],
      });
      const commit = await git.createCommit({
        ...repo, message: title, tree: tree.data.sha, parents: [sha],
      });
      await git.createRef({ ...repo, ref: `refs/heads/${branch}`, sha: commit.data.sha });
    } else {
      const diff = await repos.compareCommits({ ...repo, base: sha, head: head.data.object.sha });
      const files = diff.data.files;
      if (diff.data.status !== 'ahead' || diff.data.ahead_by !== 1 ||
          files.length !== 1 || files[0].filename !== path || files[0].status !== 'added') {
        throw Error('The delivery branch has other work; review manually');
      }
      const file = await repos.getContent({ ...repo, path, ref: head.data.object.sha });
      if (Buffer.from(file.data.content, 'base64').toString() !== report) {
        throw Error('The delivery branch contains different evidence');
      }
    }
    pr = (await pulls.create({
      ...repo, title, head: branch, base: 'main', draft: true,
      body: `## Why\n\nExercise the Shepherd delivery path with the test Worker. The report records simulated outcomes for [run ${runId}](${context.serverUrl}/${repo.owner}/${repo.repo}/actions/runs/${runId}) at ${sha}.\n\n${report}`,
    })).data;
  }
  await core.summary.addLink(`Draft report #${pr.number} (${pr.state})`, pr.html_url).write();
};
