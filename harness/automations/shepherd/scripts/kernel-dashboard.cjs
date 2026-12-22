const {parseTitle} = require('./kernel-campaigns.cjs');

const marker = '<!-- aklr-kernel-dashboard -->';

module.exports = async ({ github, context, core }) => {
  const { repo } = context;
  const { actions, issues } = github.rest;
  const since = new Date(Date.now() - 7 * 86400000).toISOString();
  const runs = await github.paginate(actions.listWorkflowRuns, {
    ...repo, workflow_id: 'kernel-campaign.yml', branch: 'main', event: 'workflow_dispatch',
    created: `>=${since}`, per_page: 100,
  });
  const threads = new Map();
  for (const run of runs) {
    const title = parseTitle(run.display_title);
    if (!title?.issue || run.head_repository?.full_name !== `${repo.owner}/${repo.repo}`) continue;
    if (!threads.has(title.issue)) threads.set(title.issue, []);
    threads.get(title.issue).push({...run, request: title.request});
  }
  for (const [number, requests] of threads) {
    try {
      const thread = { ...repo, issue_number: number };
      const comments = await github.paginate(issues.listComments, { ...thread, per_page: 100 });
      const prior = comments.find(c => c.user.login === 'github-actions[bot]' && c.body.startsWith(marker));
      const lines = [marker, '### Kernel campaigns · test Worker · last 7 days', '',
        '| Campaign | Request | Attempt | Commit | Actions | Evidence |', '|---|---|---|---|---|---|'];
      for (const run of requests) {
        const status = run.conclusion || run.status;
        const url = run.html_url;
        lines.push(`| [${run.id}](${url}) | ${run.request} | ${run.run_attempt} | \`${run.head_sha.slice(0, 12)}\` | ${status} | [Jobs and target report](${url}#summary) |`);
      }
      lines.push('', 'Each finished campaign keeps its conclusion in a comment of its own on this thread.',
        'Use `/kernel pause <run_id>`, `resume`, `cancel` or `retry` on this thread.');
      const body = lines.join('\n');
      if (!prior) await issues.createComment({ ...thread, body });
      else if (body !== prior.body) await issues.updateComment({ ...repo, comment_id: prior.id, body });
    } catch (error) {
      core.setFailed(`Cannot refresh #${number}: ${error.message}`);
    }
  }
};
