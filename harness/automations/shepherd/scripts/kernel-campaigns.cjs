// kernel-campaign.yml's run-name is "Kernel campaign #<issue, or 0> (<request>)".
const TITLE = /^Kernel campaign #(0|[1-9][0-9]{0,9}) \(((?:comment|run)-[1-9][0-9]{0,18})\)$/;

const parseTitle = title => {
  const match = TITLE.exec(title);
  return match && {issue: Number(match[1]), request: match[2]};
};

const campaignsOf = async (request, {github, context}) => {
  const runs = await github.paginate(github.rest.actions.listWorkflowRuns, {
    ...context.repo, workflow_id: 'kernel-campaign.yml', branch: 'main', event: 'workflow_dispatch', per_page: 100,
  });
  return runs.filter(run => parseTitle(run.display_title)?.request === request);
};

module.exports = {parseTitle, campaignsOf};
