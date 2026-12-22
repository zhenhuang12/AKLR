const fs = require('node:fs');

// One comment per campaign run; a rerun updates it.
module.exports = async ({github, context}) => {
  const {issues} = github.rest;
  const marker = `<!-- aklr-kernel-campaign ${context.runId} -->`;
  const body = `${marker}\n${fs.readFileSync('evidence/report.md', 'utf8')}`;
  const thread = {...context.repo, issue_number: Number(process.env.ISSUE)};
  const comments = await github.paginate(issues.listComments, {...thread, per_page: 100});
  const prior = comments.find(c => c.user?.login === 'github-actions[bot]' && c.body.startsWith(marker));
  if (prior) await issues.updateComment({...context.repo, comment_id: prior.id, body});
  else await issues.createComment({...thread, body});
};
