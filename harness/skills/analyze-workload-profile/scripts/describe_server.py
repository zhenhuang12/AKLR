USAGE = """The environment manifest of a running serving process.

Usage: describe_server.py (--url http://HOST:PORT | --up up.json) --output manifest.json [--pid PID] [--exec 'docker exec NAME']
           [--env REGEX] [--route PATH ...] [--cache DIR ...] [--sys /sys]

Describes a server that is already running, with no restart, from what the host and the server expose: the
devices, the host, the server's process tree, its limits, the software it runs on and the model it serves.
Writes one JSON document and prints its short form. Every field that could not be read is listed under
`missing` with the reason; nothing is left out silently.

gpus       per device, from the amdgpu sysfs directory (else nvidia-smi): model, VRAM, driver and its version,
           VBIOS, firmware versions, PCIe link now and at most, NUMA node and its CPUs, partition modes, the
           performance level, clock levels, power cap and critical temperature
host       CPU model, sockets, cores, threads, SMT, frequency governor; NUMA nodes with CPUs and memory; memory,
           huge pages, NUMA balancing; kernel and OS
server     the process tree: the process that listens on the URL's port (--pid when it cannot be found: reading
           another user's sockets needs root, and then the process whose argv names the port is taken), its
           ancestors that run the same program, and every descendant. Per process: pid, its pid inside its
           container (nspid, the pid a trace of that process carries), argv (the values of flags that look
           like secrets withheld, as in what the routes answer), thread names, resident memory, the
           CPUs and NUMA nodes it may run on, and its memory on each GPU (the kfd sysfs entries of ROCm:
           the device a rank holds its memory on is that rank's device). The
           tree's cgroup with its CPU, memory and pid limits and CPU throttling; the process limits; and what
           the server says of itself on --route (default /v1/models /version /get_server_info /get_model_info)
stack      read where the server runs, by one script run with the server's own Python: every installed
           distribution with its version, torch's build (version, git revision, CUDA or ROCm), the ROCm
           version files, the OS of the container, the shared libraries the tree has mapped, and per process
           its environment variables matching --env (values of names that look like secrets are withheld)
model      the model directory named in the server's argv: its config.json and the size of its files
compiled   the machine code the server wrote while it ran, read where it runs: every ELF file written since
           the server's process started under its temp directory, under the hidden directories of its home
           (where a compiler caches when nothing names a directory) and under each --cache DIR, as [first write,
           last write, path], first and last over the files beside it that share its name: a compiler's cache
           writes one file per stage, so the two bound one compilation, from the end of its first stage. A
           kernel compiled at its first use is a row whose time lies inside a step: diagnose.py reads a stall
           against these rows and read_run.py the run's requests. The rows end when the manifest was taken:
           take it again after the last window, and when the run has ended, before the server goes. Under the
           temp directory and the home only directories that changed since the server started are read (the
           home for 10 s at most, and `missing` says when that was not enough); under --cache every file is,
           and `older` counts the machine code there that predates the server: a cache kept from an earlier
           launch (null without --cache). A relaunch on a kept cache that compiles again writes somewhere:
           the rows say where

--up names a local JSON file in place of --url, such as the one an AKLR benchmark's --diagnostic mode writes: the
server is its `url`. The file is only read.

A server in a container is described from the host. The script that reads the stack must run inside: the
container is taken from the process's cgroup and entered with `docker exec` when docker is on the PATH;
--exec names another way in (podman, kubectl, nsenter), and --exec '' reads from where this script runs.
"""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

ENV = (
    r"^(CUDA|HIP|ROCM|HSA|AMD|GPU|NVIDIA|TORCH|PYTORCH|SGLANG|VLLM|AITER|TRITON|FLYDSL|AKLR|SIKL|OMP|MKL|KMP|GOMP"
    r"|NUMA|MALLOC|TCMALLOC|LD_|PYTHON|TOKENIZERS|TRANSFORMERS|HF_|SAFETENSORS|NCCL|UCX|MPI|MIOPEN|PATH$)"
)
SECRET = re.compile(r"(^|_)(TOKEN|KEY|SECRET|PASSWORD|PASSWD|CREDENTIAL)S?($|_)", re.I)
WITHHELD = re.compile(r"(^|_)(TOKEN(?!_?IDS?)|KEY|SECRET|PASSWORD|PASSWD|CREDENTIALS?)($|_)", re.I)
ROUTES = ("/v1/models", "/version", "/get_server_info", "/get_model_info")

INSIDE = r"""
import glob, json, os, re, stat, sys, tempfile, time
ask, out = json.loads(sys.argv[1]), {"python": sys.version.split()[0], "missing": {}, "processes": {}}
def attempt(table, field, read):
    try:
        table[field] = read()
    except Exception as error:
        out["missing"][field if table is out else "process %s %s" % (table["pid"], field)] = "%s: %s" % (
            type(error).__name__, error)
def packages():
    import importlib.metadata as metadata
    return {d.metadata["Name"]: d.version for d in metadata.distributions() if d.metadata["Name"]}
def torch():
    import importlib.util
    text = open(os.path.join(importlib.util.find_spec("torch").submodule_search_locations[0], "version.py")).read()
    return dict(re.findall(r"^(\w+)(?:\s*:[^=\n]+)?\s*=\s*'?([^'\n]*?)'?\s*$", text, re.M))
def rocm():
    found = {path: open(path).read().strip() for path in sorted(glob.glob("/opt/rocm*/.info/version*"))}
    if not found:
        raise FileNotFoundError("no /opt/rocm*/.info/version*")
    return found
def model():
    for path in ask["paths"]:
        if os.path.isfile(os.path.join(path, "config.json")):
            files = {name: os.path.getsize(os.path.join(path, name)) for name in sorted(os.listdir(path))
                     if os.path.isfile(os.path.join(path, name))}
            return {"path": path, "config": json.load(open(os.path.join(path, "config.json"))),
                    "files": len(files), "bytes": sum(files.values()),
                    "weight_files": sum(name.endswith((".safetensors", ".bin", ".gguf")) for name in files)}
    raise FileNotFoundError("no argument of the server names a directory with a config.json: %s" % ask["paths"])
def compiled():
    full = [os.path.realpath(path) for path in ask["caches"]]  # read whole: what predates the server is counted
    home, late = os.path.realpath(os.path.expanduser("~")), time.time() + 10
    # where a compiler writes when nothing names a directory: the temp directory, or a hidden one of the home
    usual = sorted(entry.path for entry in os.scandir(home) if entry.name.startswith(".") and entry.is_dir(
        follow_symlinks=False)) + [os.path.realpath(tempfile.gettempdir())]
    rows, older, seen = [], 0 if full else None, set()
    queue = [(path, False) for path in usual] + [(path, True) for path in full]  # popped from the end
    while queue:
        folder, named = queue.pop()
        if folder in seen:
            continue
        seen.add(folder)
        if not named and folder.startswith(home + os.sep) and time.time() > late:
            out["missing"]["compiled under " + home] = ("its hidden directories were not read to the end in 10 s: "
                                                         "name the compiler's own with --cache")
            continue
        try:
            entries = list(os.scandir(folder))
            # a file created or renamed in a directory moves the directory's time: an unchanged one holds nothing new
            changed = named or os.stat(folder).st_mtime >= ask["since"]
        except OSError:
            continue
        queue += [(entry.path, named) for entry in entries if entry.is_dir(follow_symlinks=False)]
        times = {}
        for entry in entries if changed else ():
            try:
                if entry.is_file(follow_symlinks=False):
                    times[entry.name] = entry.stat(follow_symlinks=False).st_mtime
            except OSError:
                continue
        for name, moment in times.items():
            try:
                with open(os.path.join(folder, name), "rb") as stream:
                    if (moment < ask["since"] and not named) or stream.read(4) != b"\x7fELF":
                        continue
            except OSError:
                continue
            if moment < ask["since"]:
                older += 1
                continue
            stages = [t for other, t in times.items() if other.rsplit(".", 1)[0] == name.rsplit(".", 1)[0]]
            rows.append([round(min(stages), 3), round(max(stages), 3), os.path.join(folder, name)])
    return {"roots": full + [usual[-1], os.path.join(home, ".*")], "since_unix": ask["since"], "older": older,
            "files": sorted(rows)}
attempt(out, "packages", packages)
attempt(out, "compiled", compiled)
attempt(out, "torch", torch)
attempt(out, "rocm", rocm)
attempt(out, "os", lambda: re.search(r'^PRETTY_NAME="?([^"\n]*)', open("/etc/os-release").read(), re.M).group(1))
attempt(out, "model", model)
for pid in ask["pids"]:
    row = out["processes"][str(pid)] = {"pid": pid}
    def environ():
        pairs = (item.split("=", 1) for item in open("/proc/%d/environ" % pid).read().split("\0") if "=" in item)
        return {name: "(withheld)" if re.search(ask["secret"], name, re.I) else value
                for name, value in pairs if re.search(ask["env"], name)}
    attempt(row, "environment", environ)
    attempt(row, "exe", lambda: os.readlink("/proc/%d/exe" % pid))
    attempt(row, "libraries", lambda: sorted({line.split()[-1] for line in open("/proc/%d/maps" % pid)
                                              if re.search(r"\.so(\.|$)", line.split()[-1])}))
print(json.dumps(out))
"""


class Server:
    def __init__(self, url, pid, prefix, sys_root, caches=()):
        self.url, self.sys, self.prefix, self.missing = url.rstrip("/"), sys_root, prefix, []
        self.caches = list(caches)
        self.table = {}
        for entry in os.listdir("/proc"):
            if entry.isdigit():
                try:
                    stat = Path(f"/proc/{entry}/stat").read_text().rpartition(")")[2].split()
                    self.table[int(entry)] = (
                        int(stat[1]),
                        Path(f"/proc/{entry}/cmdline").read_text().split("\0")[:-1],
                    )
                except OSError:
                    continue
        port = urllib.request.urlparse(self.url).port or 80
        self.found_by = "--pid"
        if pid is None:
            sockets = {
                line.split()[9]
                for name in ("tcp", "tcp6")
                for line in Path(f"/proc/net/{name}").read_text().splitlines()[1:]
                if line.split()[3] == "0A" and int(line.split()[1].rpartition(":")[2], 16) == port
            }
            owners = []
            for candidate in self.table:
                try:
                    links = [
                        os.readlink(f"/proc/{candidate}/fd/{fd}")
                        for fd in os.listdir(f"/proc/{candidate}/fd")
                    ]
                except OSError:
                    continue
                owners += [candidate] * any(
                    link == f"socket:[{inode}]" for link in links for inode in sockets
                )
            named = [
                candidate
                for candidate, (_, argv) in self.table.items()
                if candidate != os.getpid()
                and any(re.fullmatch(rf"(--port=|.*:)?{port}", word) for word in argv[1:])
            ]
            self.found_by = "the listening socket" if owners else "its argv names the port"
            if not (owners or named):
                raise SystemExit(
                    f"describe_server: no readable process listens on port {port} and no argv names "
                    "it; pass --pid with the server's process id"
                )
            pid = min(owners or named)
        if pid not in self.table:
            raise SystemExit(f"describe_server: no process {pid}")
        while self.table.get(self.table[pid][0], (0, []))[1][:1] == self.table[pid][1][:1]:
            pid = self.table[pid][0]
        self.root, self.tree = pid, [pid]
        for member in self.tree:
            self.tree += sorted(child for child, (parent, _) in self.table.items() if parent == member)
        cgroup = self.read(f"/proc/{pid}/cgroup", "server.cgroup") or ""
        self.cgroup = cgroup.strip().rpartition("::")[2]
        container = re.search(r"docker[-/]([0-9a-f]{64})", self.cgroup)
        self.container = container[1] if container else None
        if self.prefix is None:
            self.prefix = (
                ["docker", "exec", self.container[:12]] if container and shutil.which("docker") else []
            )

    def read(self, path, field):
        try:
            return Path(path).read_text().strip()
        except OSError as error:
            self.missing.append({"field": field, "reason": f"{path}: {error.strerror}"})

    def gpus(self):
        rows = []
        for busy in sorted(Path(self.sys).glob("class/drm/card*/device/gpu_busy_percent")):
            device = busy.parent
            name = device.resolve().name

            def field(file, device=device, name=name):
                return self.read(device / file, f"gpus.{name}.{file}")

            hwmon = next(iter(sorted(device.glob("hwmon/hwmon*"))), device / "hwmon")
            clocks = [int(level) for level in re.findall(r"(\d+)Mhz", field("pp_dpm_sclk") or "")]
            rows.append(
                {
                    "id": name,
                    "vendor": field("vendor"),
                    "device": field("device"),
                    "model": field("product_name"),
                    "product_number": field("product_number"),
                    "vram_gib": round(int(field("mem_info_vram_total") or 0) / 2**30, 1),
                    "driver": Path(os.path.realpath(device / "driver")).name,
                    "driver_version": self.read(
                        Path(self.sys) / "module/amdgpu/version", "gpus.driver_version"
                    ),
                    "vbios": field("vbios_version"),
                    "firmware": {
                        path.name.replace("_fw_version", ""): path.read_text().strip()
                        for path in sorted(device.glob("fw_version/*"))
                    },
                    "link": f"{field('current_link_speed')} x{field('current_link_width')}",
                    "link_max": f"{field('max_link_speed')} x{field('max_link_width')}",
                    "numa_node": int(field("numa_node") or -1),
                    "local_cpus": field("local_cpulist"),
                    "partition": {
                        "compute": field("current_compute_partition"),
                        "memory": field("current_memory_partition"),
                    },
                    "performance_level": field("power_dpm_force_performance_level"),
                    "sclk_levels_mhz": clocks,
                    "power_cap_w": round(
                        int(self.read(hwmon / "power1_cap", f"gpus.{name}.power1_cap") or 0) / 1e6, 1
                    ),
                    "temp_crit_c": round(
                        int(self.read(hwmon / "temp2_crit", f"gpus.{name}.temp2_crit") or 0) / 1e3, 1
                    ),
                }
            )
        if not rows and shutil.which("nvidia-smi"):
            keys = (
                "index",
                "name",
                "pci.bus_id",
                "memory.total",
                "driver_version",
                "vbios_version",
                "pcie.link.gen.current",
                "pcie.link.width.current",
            )
            listing = subprocess.run(
                ["nvidia-smi", f"--query-gpu={','.join(keys)}", "--format=csv,noheader"],
                capture_output=True,
                text=True,
            ).stdout
            rows = [
                dict(zip(keys, map(str.strip, line.split(","))))
                for line in listing.splitlines()
                if line.strip()
            ]
        if not rows:
            self.missing.append(
                {
                    "field": "gpus",
                    "reason": f"no amdgpu device under {self.sys}/class/drm and no nvidia-smi on the PATH",
                }
            )
        return rows

    def host(self):
        cpuinfo = self.read("/proc/cpuinfo", "host.cpu") or ""
        meminfo = dict(re.findall(r"^(\w+):\s+(\d+)", self.read("/proc/meminfo", "host.memory") or "", re.M))
        nodes = []
        for node in sorted(
            Path(self.sys).glob("devices/system/node/node[0-9]*"), key=lambda p: int(p.name[4:])
        ):
            total = re.search(
                r"MemTotal:\s+(\d+)", self.read(node / "meminfo", f"host.numa.{node.name}") or ""
            )
            nodes.append(
                {
                    "node": int(node.name[4:]),
                    "cpus": self.read(node / "cpulist", f"host.numa.{node.name}"),
                    "mem_gib": round(int(total[1]) / 2**20, 1) if total else None,
                }
            )
        release = self.read("/etc/os-release", "host.os") or ""
        return {
            "kernel": os.uname().release,
            "os": (re.search(r'^PRETTY_NAME="?([^"\n]*)', release, re.M) or [None] * 2)[1],
            "cpu": {
                "model": (re.search(r"model name\s*:\s*(.+)", cpuinfo) or [None] * 2)[1],
                "sockets": len(set(re.findall(r"physical id\s*:\s*(\d+)", cpuinfo))),
                "cores": len(
                    set(re.findall(r"physical id\s*:\s*(\d+)\n(?:.*\n)*?core id\s*:\s*(\d+)", cpuinfo))
                ),
                "threads": len(re.findall(r"^processor\s*:", cpuinfo, re.M)),
                "smt": self.read(Path(self.sys) / "devices/system/cpu/smt/active", "host.cpu.smt"),
                "governor": self.read(
                    Path(self.sys) / "devices/system/cpu/cpu0/cpufreq/scaling_governor", "host.cpu.governor"
                ),
            },
            "numa": nodes,
            "memory": {
                "total_gib": round(int(meminfo.get("MemTotal", 0)) / 2**20, 1),
                "available_gib": round(int(meminfo.get("MemAvailable", 0)) / 2**20, 1),
                "hugepages_total": int(meminfo.get("HugePages_Total", 0)),
                "transparent_hugepage": self.read(
                    Path(self.sys) / "kernel/mm/transparent_hugepage/enabled",
                    "host.memory.transparent_hugepage",
                ),
            },
            "numa_balancing": self.read("/proc/sys/kernel/numa_balancing", "host.numa_balancing"),
            "loadavg": self.read("/proc/loadavg", "host.loadavg"),
        }

    def processes(self):
        located = {}
        for node in Path(self.sys).glob("class/kfd/kfd/topology/nodes/*"):
            properties = dict(
                re.findall(r"^(\w+) (\d+)$", self.read(node / "properties", "server.gpu ids") or "", re.M)
            )
            place = int(properties.get("location_id", 0))
            if int(properties.get("simd_count", 0)):
                located[(node / "gpu_id").read_text().strip()] = (
                    f"{int(properties.get('domain', 0)):04x}:{place >> 8:02x}:{place >> 3 & 31:02x}.{place & 7}"
                )
        rows = []
        for pid in self.tree:
            status = dict(
                re.findall(r"^(\w+):\s+(.*)$", self.read(f"/proc/{pid}/status", f"process {pid}") or "", re.M)
            )
            names = {}
            for task in Path(f"/proc/{pid}/task").glob("*/comm"):
                try:
                    names[task.read_text().strip()] = names.get(task.read_text().strip(), 0) + 1
                except OSError:
                    continue
            held = {
                located.get(path.name[5:], path.name[5:]): round(int(path.read_text()) / 2**20)
                for path in Path(self.sys).glob(f"class/kfd/kfd/proc/{pid}/vram_*")
            }
            words = self.table[pid][1]
            argv = [
                word.partition("=")[0] + "=(withheld)"
                if "=" in word and self.secret(word.partition("=")[0])
                else "(withheld)"
                if index
                and words[index - 1].startswith("-")
                and "=" not in words[index - 1]
                and self.secret(words[index - 1])
                and not word.startswith("-")
                else word
                for index, word in enumerate(words)
            ]
            rows.append(
                {
                    "pid": pid,
                    "nspid": int(status.get("NSpid", str(pid)).split()[-1]),
                    "ppid": self.table[pid][0],
                    "comm": status.get("Name"),
                    "argv": argv,
                    "threads": int(status.get("Threads", 0)),
                    "thread_names": dict(sorted(names.items(), key=lambda item: -item[1])),
                    "rss_gib": round(int(status.get("VmRSS", "0").split()[0]) / 2**20, 2),
                    "cpus_allowed": status.get("Cpus_allowed_list"),
                    "mems_allowed": status.get("Mems_allowed_list"),
                    "gpu_vram_mib": {gpu: mib for gpu, mib in sorted(held.items()) if mib},
                }
            )
        return rows

    @staticmethod
    def secret(name):
        return bool(WITHHELD.search(name.lstrip("-").replace("-", "_")))

    @classmethod
    def withhold(cls, answer):
        if isinstance(answer, dict):
            return {
                key: "(withheld)" if cls.secret(str(key)) and value else cls.withhold(value)
                for key, value in answer.items()
            }
        return [cls.withhold(value) for value in answer] if isinstance(answer, list) else answer

    def limits(self):
        group = Path(self.sys) / "fs/cgroup" / self.cgroup.lstrip("/")
        files = (
            "cpu.max",
            "cpuset.cpus.effective",
            "cpuset.mems.effective",
            "memory.max",
            "memory.high",
            "memory.current",
            "pids.max",
            "cpu.stat",
        )
        table = {name: self.read(group / name, f"server.limits.{name}") for name in files}
        table["cpu.stat"] = dict(re.findall(r"^(\w+) (\d+)$", table["cpu.stat"] or "", re.M))
        limits = self.read(f"/proc/{self.root}/limits", "server.limits.process") or ""
        table["process"] = {
            name.strip(): soft for name, soft in re.findall(r"^(Max [a-z ]+?)\s{2,}(\S+)", limits, re.M)
        }
        return table

    def routes(self, routes):
        answers = {}
        for route in routes:
            try:
                with urllib.request.urlopen(self.url + route, timeout=10) as response:
                    answers[route] = self.withhold(json.loads(response.read(1 << 20)))
            except (OSError, ValueError) as error:
                self.missing.append({"field": f"server.routes.{route}", "reason": str(error)})
        return answers

    def inside(self, env):
        argv = [word for pid in self.tree for word in self.table[pid][1]]
        ticks = int(Path(f"/proc/{self.root}/stat").read_text().rpartition(")")[2].split()[19])
        boot = int(re.search(r"^btime (\d+)", Path("/proc/stat").read_text(), re.M)[1])
        ask = {
            "pids": [row["nspid"] if self.prefix else row["pid"] for row in self.rows],
            "env": env,
            "secret": SECRET.pattern,
            "paths": list(dict.fromkeys(word for word in argv if word.startswith("/"))),
            "since": round(boot + ticks / os.sysconf("SC_CLK_TCK"), 3),
            "caches": self.caches,
        }
        python = "python3"
        if "python" in self.table[self.root][1][0]:
            if os.stat(f"/proc/{self.root}").st_uid in (0, os.getuid()):
                python = self.table[self.root][1][0]
            else:
                self.missing.append(
                    {
                        "field": "stack",
                        "reason": f"process {self.root} is another user's: read with "
                        "python3 on the path, not with the interpreter its argv names",
                    }
                )
        said = ""
        try:
            ran = subprocess.run(
                [*self.prefix, python, "-c", INSIDE, json.dumps(ask)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            said = ran.stderr
            answer = json.loads(ran.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            reason = (said.strip().splitlines() or [str(error)])[-1]
            hint = (
                f"; the server runs in container {self.container[:12]}: pass --exec with a command that enters "
                "it"
                if self.container and not self.prefix
                else ""
            )
            self.missing.append(
                {
                    "field": "stack, model, compiled code, process environment and libraries",
                    "reason": f"{' '.join([*self.prefix, python])}: {reason}{hint}",
                }
            )
            return {}, None, None
        self.missing += [
            {"field": field, "reason": reason} for field, reason in answer.pop("missing").items()
        ]
        mapped = set()
        for row in self.rows:
            row.update(
                {
                    key: value
                    for key, value in answer["processes"]
                    .get(str(row["nspid"] if self.prefix else row["pid"]), {})
                    .items()
                    if key != "pid"
                }
            )
            mapped.update(row.get("libraries", ()))
            row["libraries"] = len(row.get("libraries", ()))
        stack = {key: value for key, value in answer.items() if key not in ("processes", "model", "compiled")}
        return {**stack, "libraries": sorted(mapped)}, answer.get("model"), answer.get("compiled")

    def manifest(self, routes, env):
        self.rows = self.processes()
        stack, model, compiled = self.inside(env)
        return {
            "url": self.url,
            "taken_at_unix": round(time.time(), 3),
            "gpus": self.gpus(),
            "host": self.host(),
            "server": {
                "pid": self.root,
                "found_by": self.found_by,
                "container": self.container,
                "entered_with": " ".join(self.prefix) or None,
                "cgroup": self.cgroup,
                "limits": self.limits(),
                "routes": self.routes(routes),
                "processes": self.rows,
            },
            "stack": stack,
            "model": model,
            "compiled": compiled,
            "missing": self.missing,
        }


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    server = parser.add_mutually_exclusive_group(required=True)
    server.add_argument("--url", help="the server, as http://HOST:PORT")
    server.add_argument(
        "--up", type=Path, help="a local JSON file of the run (url, role, ...): the server is its `url`"
    )
    parser.add_argument("--output", type=Path, required=True, help="write the manifest here as JSON")
    parser.add_argument("--pid", type=int, help="a process of the server, when it is not found from the port")
    parser.add_argument(
        "--exec",
        dest="prefix",
        metavar="COMMAND",
        help="a command that runs its arguments where the server runs; default: docker exec into "
        "the container of the server's cgroup, else none",
    )
    parser.add_argument("--env", default=ENV, metavar="REGEX", help="names of environment variables to keep")
    parser.add_argument(
        "--route", action="append", help=f"a GET route that describes the server; default {ROUTES}"
    )
    parser.add_argument(
        "--cache",
        action="append",
        default=[],
        metavar="DIR",
        help="a compiler's cache directory, where the server runs, read whole beside the temp "
        "directory and the home's hidden ones: what it kept from an earlier launch; repeat",
    )
    parser.add_argument(
        "--sys", default="/sys", help="the sysfs to read (a saved copy; default: %(default)s)"
    )
    args = parser.parse_args()
    if args.up:
        up = json.loads(args.up.read_text())
        if not up.get("url"):
            parser.error(f"{args.up} has no url: the run is not serving yet")
        args.url = up["url"]
    server = Server(
        args.url, args.pid, None if args.prefix is None else shlex.split(args.prefix), args.sys, args.cache
    )
    manifest = server.manifest(args.route or ROUTES, args.env)
    args.output.write_text(json.dumps(manifest, indent=1) + "\n")
    host, stack = manifest["host"], manifest["stack"]
    print(
        f"== {args.url}: process {server.root} ({server.found_by}), {len(server.tree)} processes, "
        f"{sum(row['threads'] for row in server.rows)} threads"
        + (f", container {server.container[:12]}" if server.container else "")
        + (f", read through `{' '.join(server.prefix)}`" if server.prefix else "")
    )
    print(
        f"host: {host['cpu']['model']}, {host['cpu']['sockets']} socket(s), {host['cpu']['cores']} cores, "
        f"{host['cpu']['threads']} threads, {len(host['numa'])} NUMA node(s), {host['memory']['total_gib']} GiB; "
        f"kernel {host['kernel']}, {host['os']}"
    )
    for gpu in manifest["gpus"]:
        print(
            "gpu "
            + "  ".join(
                str(gpu.get(key))
                for key in ("id", "model", "vram_gib", "driver_version", "vbios", "link", "numa_node")
                if key in gpu
            )
            if "id" in gpu
            else "gpu " + "  ".join(gpu.values())
        )
    print("pid      nspid threads rss_gib  most VRAM on: MiB            argv")
    for row in server.rows:
        held = max(row["gpu_vram_mib"].items(), key=lambda item: item[1], default=("", ""))
        print(
            f"{row['pid']:<8} {row['nspid']:<5} {row['threads']:>7} {row['rss_gib']:>7}  "
            f"{f'{held[0]}: {held[1]}':28} {' '.join(row['argv'])[:90]}"
        )
    if stack:
        shown = re.compile(
            r"^(torch|vllm|sglang|triton|transformers|tokenizers|aiter|flydsl|aklr|sikl|numpy|"
            r"safetensors|xformers|flash.attn|tensorrt.*|nvidia-.*|amd.*)$",
            re.I,
        )
        print(
            f"stack: {stack.get('os')}, python {stack.get('python')}, torch {stack.get('torch')}, "
            f"ROCm {list((stack.get('rocm') or {}).values())[:1]}; {len(stack.get('packages') or {})} packages: "
            + ", ".join(
                f"{name} {version}"
                for name, version in sorted((stack.get("packages") or {}).items())
                if shown.match(name)
            )
        )
    if manifest["model"]:
        config = manifest["model"]["config"]
        print(
            f"model: {manifest['model']['path']}, {manifest['model']['bytes'] / 2**30:.1f} GiB in "
            f"{manifest['model']['weight_files']} weight file(s); config: "
            + ", ".join(
                f"{key}={config[key]}" for key in sorted(config) if not isinstance(config[key], (dict, list))
            )[:400]
        )
    if manifest["compiled"]:
        wrote, taken = manifest["compiled"], manifest["taken_at_unix"]
        print(
            f"compiled: {len(wrote['files'])} file(s) of machine code written under {', '.join(wrote['roots'])} "
            f"since the server started {taken - wrote['since_unix']:.0f} s ago, "
            f"{sum(row[1] > taken - 60 for row in wrote['files'])} of them in the last minute"
            + (
                "; a server told to compile elsewhere (TRITON_CACHE_DIR, a volume) needs --cache DIR"
                if wrote["older"] is None
                else f"; {wrote['older']} older than the server: "
                + ("a cache kept from an earlier launch" if wrote["older"] else "no cache was kept from one")
            )
        )
    print(
        f"missing ({len(manifest['missing'])}):"
        + "".join(f"\n  {row['field']}: {row['reason']}" for row in manifest["missing"])
    )


if __name__ == "__main__":
    main()
