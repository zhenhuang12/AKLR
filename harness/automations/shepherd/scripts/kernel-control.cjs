// Issue and same-repository pull request ChatOps for kernel campaign runs of the repository the
// workflow runs in. Run it only from the trusted main checkout.
// An accepted command carries a +1 reaction from github-actions[bot]; those reactions are the
// trusted command history that tells a paused run from a cancelled one.
const {parseTitle} = require('./kernel-campaigns.cjs');

const CAMPAIGN_WORKFLOW = '.github/workflows/kernel-campaign.yml';
const BOT = 'github-actions[bot]';
const COMMAND = /^\/kernel (pause|resume|cancel|retry) ([1-9][0-9]{0,15})$/;

module.exports = async ({github, context, core}) => {
  const {comment, issue} = context.payload;
  const repository = `${context.repo.owner}/${context.repo.repo}`;
  if (context.payload.repository.full_name !== repository || context.eventName !== 'issue_comment' ||
      context.payload.action !== 'created' || context.payload.repository.default_branch !== 'main' ||
      context.ref !== 'refs/heads/main') {
    throw new Error('Kernel control runs only for new issue or pull request comments, from trusted main.');
  }

  const botMarks = async commentId => {
    const reactions = await github.paginate(github.rest.reactions.listForIssueComment,
      {...context.repo, comment_id: commentId, per_page: 100});
    return reactions.filter(r => r.user?.login === BOT && r.user?.type === 'Bot').map(r => r.content);
  };
  const finish = async (result, reason, {reply = true, action = '', runId = ''} = {}) => {
    core.setOutput('result', result);
    core.setOutput('command', action);
    core.setOutput('run_id', runId);
    await github.rest.reactions.createForIssueComment({...context.repo, comment_id: comment.id,
      content: result === 'applied' ? '+1' : '-1'});
    if (reply && result !== 'applied') {
      const subject = action ? `\`/kernel ${action} ${runId}\`` : 'Kernel control';
      await github.rest.issues.createComment({...context.repo, issue_number: issue.number,
        body: `@${comment.user.login} ${subject} was ${result}: ${reason}`});
    }
    await core.summary.addRaw(`Kernel control ${result}: ${reason}\n`).write();
  };

  const handled = await botMarks(comment.id);
  if (handled.includes('+1') || handled.includes('-1')) {
    core.setOutput('result', 'ignored');
    await core.summary.addRaw(`Kernel control ignored comment ${comment.id}: it was already handled.\n`).write();
    return;
  }
  if (comment.user.type !== 'User') return finish('rejected', 'only people may control campaigns.', {reply: false});
  const {data: access} = await github.rest.repos.getCollaboratorPermissionLevel({
    ...context.repo, username: comment.user.login})
    .catch(error => { if (error.status === 404) return {data: {permission: 'none'}}; throw error; });
  if (!['admin', 'write'].includes(access.permission)) {
    return finish('rejected', 'controlling a campaign needs write permission.', {reply: false});
  }
  const parsed = COMMAND.exec(comment.body.trim());
  if (!parsed) return finish('rejected', 'use `/kernel pause|resume|cancel|retry <run_id>`.');
  const [, action, runId] = parsed;
  const named = {action, runId};
  if (issue.pull_request) {
    const {data: pull} = await github.rest.pulls.get({...context.repo, pull_number: issue.number});
    if (pull.head.repo?.full_name !== repository) {
      return finish('rejected', 'pull requests from forks cannot control campaigns.', named);
    }
  }

  const {data: workflow} = await github.rest.actions.getWorkflow({...context.repo, workflow_id: 'kernel-campaign.yml'});
  const run = await github.rest.actions.getWorkflowRun({...context.repo, run_id: Number(runId)})
    .then(response => response.data, error => { if (error.status === 404) return null; throw error; });
  if (!run || workflow.path !== CAMPAIGN_WORKFLOW || run.workflow_id !== workflow.id ||
      run.event !== 'workflow_dispatch' || run.head_branch !== 'main' ||
      run.repository?.full_name !== repository || run.head_repository?.full_name !== repository ||
      parseTitle(run.display_title)?.issue !== issue.number) {
    return finish('rejected', `run ${runId} is not a main-branch kernel campaign for this issue.`, named);
  }

  const comments = await github.paginate(github.rest.issues.listComments,
    {...context.repo, issue_number: issue.number, per_page: 100});
  const accepted = [];
  for (const earlier of comments.filter(c => c.id < comment.id).sort((a, b) => a.id - b.id)) {
    const match = COMMAND.exec(earlier.body.trim());
    if (match?.[2] === runId && earlier.user?.type === 'User' && earlier.created_at === earlier.updated_at &&
        (await botMarks(earlier.id)).includes('+1')) {
      accepted.push(match[1]);
    }
  }
  const cancelled = accepted.includes('cancel');
  const paused = accepted.filter(a => a === 'pause' || a === 'resume').at(-1) === 'pause';
  const finished = run.status === 'completed';
  const reject = reason => finish('rejected', reason, named);

  if (cancelled) {
    return finish(action === 'cancel' ? 'ignored' : 'rejected',
      `run ${runId} was cancelled; start a new campaign instead.`, named);
  }
  try {
    if (action === 'cancel' && !finished) {
      await github.rest.actions.cancelWorkflowRun({...context.repo, run_id: run.id});
    }
    if (action === 'pause') {
      if (paused) return finish('ignored', `run ${runId} is already paused.`, named);
      if (finished) return reject(`run ${runId} has finished; retry a failed run instead.`);
      await github.rest.actions.cancelWorkflowRun({...context.repo, run_id: run.id});
    }
    if (action === 'resume' || action === 'retry') {
      if (action === 'resume' && !paused) return reject(`run ${runId} is not paused.`);
      if (action === 'retry' && paused) return reject(`run ${runId} is paused; resume it instead.`);
      if (!finished) return reject(`run ${runId} is still ${run.status}; try again when it has stopped.`);
      if (run.conclusion === 'success') return reject(`run ${runId} succeeded; nothing to rerun.`);
      await github.rest.actions.reRunWorkflowFailedJobs({...context.repo, run_id: run.id});
    }
  } catch (error) {
    return finish('rejected', `GitHub refused it (${error.status ?? 'error'}): ${error.message}`, named);
  }
  return finish('applied', `${action} run ${runId} at attempt ${run.run_attempt}.`, named);
};
