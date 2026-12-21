const {test} = require('node:test');
const assert = require('node:assert/strict');
const control = require('../../automations/shepherd/scripts/kernel-control.cjs');

const BOT = {login: 'github-actions[bot]', type: 'Bot'};

function command(id, body, {edited = false, marks = []} = {}) {
  const created = '2026-12-21T00:00:00Z';
  return {id, body, user: {login: 'writer', type: 'User'}, created_at: created,
    updated_at: edited ? '2026-12-21T01:00:00Z' : created, marks};
}

function fixture(body, {permission = 'write', run = {}, history = [], repository = 'AMD-AGI/AKLR',
  pullHead, marks = []} = {}) {
  const [owner, repo] = repository.split('/');
  const calls = [];
  const current = command(1000, body, {marks});
  const comments = [...history, current];
  const workflowRun = {id: 123, workflow_id: 7, event: 'workflow_dispatch', head_branch: 'main',
    display_title: 'Kernel campaign #42', status: 'in_progress', conclusion: null, run_attempt: 1,
    repository: {full_name: repository}, head_repository: {full_name: repository}, ...run};
  const actions = {
    getWorkflow: async () => ({data: {id: 7, path: '.github/workflows/kernel-campaign.yml'}}),
    getWorkflowRun: async params => {
      assert.equal(params.run_id, 123);
      return {data: workflowRun};
    },
    cancelWorkflowRun: async params => { calls.push(['cancel', params.run_id]); },
    reRunWorkflowFailedJobs: async params => { calls.push(['rerun', params.run_id]); },
  };
  const issues = {
    listComments: () => {},
    createComment: async params => { calls.push(['reply', params.body]); },
  };
  const reactions = {
    listForIssueComment: () => {},
    createForIssueComment: async params => { calls.push(['react', params.comment_id, params.content]); },
  };
  const github = {
    rest: {
      actions, issues, reactions,
      pulls: {get: async params => {
        assert.equal(params.pull_number, 42);
        return {data: {head: {repo: {full_name: pullHead}}}};
      }},
      repos: {getCollaboratorPermissionLevel: async params => {
        assert.equal(params.username, 'writer');
        return {data: {permission}};
      }},
    },
    paginate: async (method, params) => {
      if (method === issues.listComments) {
        assert.equal(params.issue_number, 42);
        return comments;
      }
      assert.equal(method, reactions.listForIssueComment);
      const found = comments.find(c => c.id === params.comment_id);
      return found.marks.map(content => ({content, user: BOT}));
    },
  };
  const outputs = {};
  const context = {
    eventName: 'issue_comment', ref: 'refs/heads/main', repo: {owner, repo},
    payload: {action: 'created', repository: {full_name: repository, default_branch: 'main'},
      issue: {number: 42, ...(pullHead ? {pull_request: {}} : {})},
      comment: current},
  };
  const core = {
    setOutput: (key, value) => { outputs[key] = value; },
    summary: {addRaw() { return this; }, write: async () => {}},
  };
  return {args: {github, context, core}, calls, outputs};
}

test('pause cancels the linked in-progress campaign run and records the command', async () => {
  const f = fixture('/kernel pause 123');
  await control(f.args);
  assert.deepEqual(f.calls, [['cancel', 123], ['react', 1000, '+1']]);
  assert.equal(f.outputs.result, 'applied');
});

test('resume reruns the failed and cancelled jobs of a run paused by a trusted command', async () => {
  const f = fixture('/kernel resume 123', {run: {status: 'completed', conclusion: 'cancelled'},
    history: [command(900, '/kernel pause 123', {marks: ['+1']})]});
  await control(f.args);
  assert.deepEqual(f.calls, [['rerun', 123], ['react', 1000, '+1']]);
});

test('cancel is final: a cancelled run is neither resumed nor retried', async () => {
  for (const body of ['/kernel resume 123', '/kernel retry 123']) {
    const f = fixture(body, {run: {status: 'completed', conclusion: 'cancelled'},
      history: [command(900, '/kernel pause 123', {marks: ['+1']}),
        command(901, '/kernel cancel 123', {marks: ['+1']})]});
    await control(f.args);
    assert.equal(f.outputs.result, 'rejected');
    assert.deepEqual(f.calls.slice(0, 1), [['react', 1000, '-1']]);
  }
});

test('only unedited commands accepted by the workflow count as history', async () => {
  const history = [command(900, '/kernel pause 123', {marks: ['+1'], edited: true}),
    command(901, '/kernel pause 123', {marks: ['-1']}),
    command(902, '/kernel pause 123')];
  const f = fixture('/kernel resume 123', {run: {status: 'completed', conclusion: 'cancelled'}, history});
  await control(f.args);
  assert.equal(f.outputs.result, 'rejected');
  assert.ok(!f.calls.some(([kind]) => kind === 'rerun'));
});

test('controls campaigns in the repository the workflow runs in, such as an acceptance fork', async () => {
  const f = fixture('/kernel pause 123', {repository: 'zhenhuang12/AKLR'});
  await control(f.args);
  assert.deepEqual(f.calls, [['cancel', 123], ['react', 1000, '+1']]);
});

test('rejects a campaign run that belongs to another repository', async () => {
  const f = fixture('/kernel pause 123', {repository: 'zhenhuang12/AKLR',
    run: {repository: {full_name: 'AMD-AGI/AKLR'}, head_repository: {full_name: 'AMD-AGI/AKLR'}}});
  await control(f.args);
  assert.equal(f.outputs.result, 'rejected');
  assert.ok(!f.calls.some(([kind]) => kind === 'cancel'));
});

test('accepts same-repository pull request threads and rejects fork pull request threads', async () => {
  const same = fixture('/kernel pause 123', {pullHead: 'AMD-AGI/AKLR'});
  await control(same.args);
  assert.equal(same.outputs.result, 'applied');

  const fork = fixture('/kernel pause 123', {pullHead: 'someone/AKLR'});
  await control(fork.args);
  assert.equal(fork.outputs.result, 'rejected');
  assert.ok(!fork.calls.some(([kind]) => kind === 'cancel'));
});

test('retry reruns a failed run that was not paused or cancelled', async () => {
  const f = fixture('/kernel retry 123', {run: {status: 'completed', conclusion: 'failure', run_attempt: 2}});
  await control(f.args);
  assert.deepEqual(f.calls, [['rerun', 123], ['react', 1000, '+1']]);
});

test('ignores people without write permission without acting or replying', async () => {
  const f = fixture('/kernel cancel 123', {permission: 'read'});
  await control(f.args);
  assert.deepEqual(f.calls, [['react', 1000, '-1']]);
});

test('rejects a campaign run linked to another issue by its run name', async () => {
  const f = fixture('/kernel cancel 123', {run: {display_title: 'Kernel campaign #420'}});
  await control(f.args);
  assert.equal(f.outputs.result, 'rejected');
  assert.ok(!f.calls.some(([kind]) => kind === 'cancel'));
});

test('a rerun of the control job does not handle the same comment twice', async () => {
  const f = fixture('/kernel retry 123', {marks: ['+1'],
    run: {status: 'completed', conclusion: 'failure'}});
  await control(f.args);
  assert.equal(f.outputs.result, 'ignored');
  assert.deepEqual(f.calls, []);
});
