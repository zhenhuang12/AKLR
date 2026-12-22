"""Run a group's kernel targets at once on disjoint GPUs of one node."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.scenario import RESULTS_DIRECTORY, Outcome, Result
from kernel.kernel_campaign import MODEL, KernelCampaign
from kernel.kernel_scenario import NODE_DEVICES, KernelScenario
from kernel.measurement import measure_kernels
from kernel.model_proxy import start_model_proxy
from kernel.simulation import simulate


def check_device_variables(targets):
    rocr_devices = os.environ.get("ROCR_VISIBLE_DEVICES")
    needed = sum(target.ranks for target in targets)
    if rocr_devices is not None and len(rocr_devices.split(",")) < needed:
        raise ValueError(
            f"ROCR_VISIBLE_DEVICES must expose the {needed} devices the targets need: {rocr_devices!r}"
        )
    for name in ("CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        if name in os.environ:
            raise ValueError(f"{name} would conflict with the HIP_VISIBLE_DEVICES each target is given")


def hide_results():
    """Keep results and saved states from the agents' users."""
    for directory in (RESULTS_DIRECTORY, Path("checkpoints")):
        directory.mkdir(exist_ok=True)
        directory.chmod(0o700)


def assign_devices(targets):
    """Give every target the node's next free devices."""
    assignments = []
    next_device = 0
    for target in targets:
        assignments.append((target, list(range(next_device, next_device + target.ranks))))
        next_device += target.ranks
    return assignments


def run_target(target, devices, model_url):
    """The target's result. One target's failure leaves the others running."""
    try:
        if target.simulate:
            return simulate(target, devices)
        if target.measure:
            return measure_kernels(target, devices)
        return KernelCampaign(target, devices, model_url).run()
    except Exception as error:
        print(f"{target.id}: {error}", flush=True)
        details = {"devices": devices, "reason": str(error)[-500:]}
        return Result(target=target, outcome=Outcome.FAILURE, details=details)


def main():
    targets = KernelScenario().unfinished_targets()
    check_device_variables(targets)
    hide_results()
    # Taken out of the environment, so that no process started from here inherits it.
    model_key = os.environ.pop("MODEL_API_KEY", "")
    needs_model = any(target.schema for target in targets)
    model_url = start_model_proxy(os.environ["MODEL_BASE_URL"], model_key, MODEL) if needs_model else ""
    outcomes = []
    # Each result is saved as soon as its target ends, whatever the others still do.
    with ThreadPoolExecutor(NODE_DEVICES) as pool:
        running = [pool.submit(run_target, *assignment, model_url) for assignment in assign_devices(targets)]
        for ended in as_completed(running):
            result = ended.result()
            result.save()
            print(f"{result.target.id}: {result.status}", flush=True)
            outcomes.append(result.outcome)
    return 0 if all(outcome.is_final for outcome in outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
