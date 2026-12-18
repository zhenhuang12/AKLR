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
        result = pod.run_command("GPU arithmetic", "python3 -", re.compile(rb"verified [12] GPUs\n"), program.encode())
        print(result[0].decode())
