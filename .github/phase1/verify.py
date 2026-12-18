import os, sys, tempfile, re
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'scripts'))
from safe import client, config, ssh
settings = config.read_config('workflows/shared/safe-mcp.md')
env = os.environ
identity = ssh.workload_identity_from_env(env, settings)
count = int(env['POD_GPUS'])
program = f"""
import torch
assert torch.cuda.device_count() == {count}, torch.cuda.device_count()
for i in range({count}):
    assert torch.ones(16,device=f'cuda:{{i}}').sum().item() == 16
print('verified {count} GPUs')
"""
with tempfile.TemporaryDirectory(dir=env['RUNNER_TEMP']) as folder:
    with ssh.open_pod_session(client.SafeClient(settings, env), settings, env, *identity, Path(folder)) as (pod, _):
        call = pod.run_ssh_command
        def lose_first_reply(*args, **kwargs):
            output = call(*args, **kwargs)
            print('First reply intentionally dropped',output.decode())
            pod.run_ssh_command = call
            raise ssh.SshConnectionError("controlled missing reply")
        pod.run_ssh_command = lose_first_reply
        result = pod.run_command("GPU arithmetic", "python3 -", re.compile(rb"verified [12] GPUs\n"), program.encode())
        print(result[0].decode())

import time
from safe import workload
api=client.SafeClient(settings,env)
user=workload.fetch_current_user_id(api)
for _ in range(36):
    current=workload.fetch_verified_workload(api,settings,*identity,user,missing_ok=True)
    if current is None or current['phase'] in workload.TERMINAL_WORKLOAD_PHASES:
        print('Lifetime limit confirmed',identity[0],current['phase'] if current else 'absent')
        break
    time.sleep(5)
else:
    raise RuntimeError('SaFE workload did not end after its 2 minute lifetime')
