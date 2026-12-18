// Only the issue number crosses this boundary. The dashboard reads the evidence itself.
module.exports = async function refresh(github, context) {
  const item = context.payload.inputs.issue;
  if (!/^[1-9][0-9]{0,9}$/.test(item)) {
    throw new Error("Invalid campaign issue number");
  }
  await github.rest.actions.createWorkflowDispatch({
    ...context.repo,
    workflow_id: "shepherd-dashboard.yml",
    ref: "main",
    inputs: { item_number: item },
  });
};
