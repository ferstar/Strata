"""Opt-in Linux experiment for #8512 reads; no changes to the engine.

Run on a disposable systemd service whose unit name begins with
strata8512-reclaim-, on an idle CUDA host. The service account needs noninteractive
permission to change MemoryHigh on that unit only. Pass a text-only, single-GPU
engine configuration against a model you can read. The config is used only for
model inputs and engine arguments; auth, integrations, logging and environment
are not inherited. The runner adds its own loopback port and private test root.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request

MIB = 1024 * 1024
FLOOR_MIB = 512
PAIRS = {
    "--conversation-cache-mib": "3072",
    "--conversation-cache-min-free-mib": str(FLOOR_MIB),
    "--conversation-cache-slots": "4",
    "--conversation-cache-min-tokens": "1024",
    "--conversation-spill-mib": "8192",
    "--session-min-free-mib": "1024",
    "--prompt-cache": "5",
    "--prompt-cache-every": "4096",
    "--spec": "2",
    "--suffix-draft": "0",
}
# Keep model/geometry inputs plus the engine's memory layout, not arbitrary
# executable hooks, file writers, inherited server configuration or env.
READ_ONLY = frozenset({
    "--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--expert-profile",
    "--expert-cache", "--prefill", "--max-context", "--kv", "--kv-resident",
    "--vram-reserve-mib", "--mtp",
})
PATH_FLAGS = frozenset({"--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--expert-profile", "--mtp"})


def record(kind, **fields):
    print(json.dumps({"kind": kind, **fields}, sort_keys=True), flush=True)


def inventory(tag, mode, lines):
    rows = "\n".join(f"{tag} parcel {i:05d}: amber leaf, cobalt box, quartz reed, mint ribbon; seal checked."
                     for i in range(lines))
    return f"{tag} synthetic inventory ledger.\n{rows}\n{mode}: continue the ledger with the two words {tag} Verified only."


def cgroup_path(unit):
    cg = next(line.split("::", 1)[1] for line in Path("/proc/self/cgroup").read_text().splitlines()
              if line.startswith("0::"))
    if not re.fullmatch(r"strata8512-reclaim-[a-f0-9]{8}\.service", unit) or Path(cg).name != unit:
        raise RuntimeError("memory control permitted only on this dedicated test unit")
    path = Path("/sys/fs/cgroup") / cg.lstrip("/")
    if (path / "memory.high").read_text().strip() != "max":
        raise RuntimeError("the disposable test unit must start with unlimited MemoryHigh")
    return path


def change_high(unit, value):
    subprocess.run(["sudo", "-n", "/usr/bin/systemctl", "set-property", "--runtime", unit,
                    f"MemoryHigh={value}"], check=True, timeout=7)


@contextlib.contextmanager
def pressure(unit, cg, headroom_mib):
    current = int((cg / "memory.current").read_text())
    stat = {k: int(v) for k, v in (line.split() for line in (cg / "memory.stat").read_text().splitlines())}
    # STRATA_MEM_CREDIT_INACTIVE=1 pins the engine to this exact credit rule.
    credit = max(0, min(current, stat["inactive_file"]) - stat["file_dirty"] - stat["file_writeback"])
    goal = (FLOOR_MIB + headroom_mib) * MIB
    high = ((current - credit + goal) // 4096) * 4096
    if high <= 0 or high >= int((cg / "memory.max").read_text()):
        raise RuntimeError("soft cap would not isolate the experiment")
    try:
        change_high(unit, high)
        actual = int((cg / "memory.high").read_text())
        if actual != high:
            raise RuntimeError("test cgroup did not receive the expected soft cap")
        record("soft_limit", current_mib=round(current/MIB, 1), inactive_credit_mib=round(credit/MIB, 1),
               high_mib=round(actual/MIB, 1), expected_available_mib=round((actual-current+credit)/MIB, 1))
        yield
    finally:
        change_high(unit, "infinity")


def disk_artifacts(tier):
    """The immutable snapshot/index data both arms must start with."""
    out = {}
    for path in sorted(tier.rglob("*")):
        if path.suffix not in (".session", ".meta"):
            continue
        digest = hashlib.sha256()
        with path.open("rb") as src:
            for chunk in iter(lambda: src.read(4*MIB), b""):
                digest.update(chunk)
        out[path.relative_to(tier).as_posix()] = digest.hexdigest()
    return out


class Probe:
    def __init__(self, args):
        self.a = args
        self.source = json.loads(args.profile.read_text())
        self.home = args.work
        self.base = f"http://127.0.0.1:{args.port}"
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.deadline = time.monotonic() + 240
        self.model = self.source["model_name"]
        self.tpl_flags = {}
        incoming = self.source["args"]
        for i, key in enumerate(incoming[:-1]):
            if key in READ_ONLY:
                value = incoming[i+1]
                if key in PATH_FLAGS and (not Path(value).is_absolute() or not Path(value).exists()):
                    raise RuntimeError(f"model input {key} must be an existing absolute path")
                self.tpl_flags[key] = value
        if "--pack" not in self.tpl_flags or not Path(self.source["tokenizer"]).is_absolute():
            raise RuntimeError("test profile needs absolute --pack and tokenizer paths")
        if int(self.tpl_flags.get("--max-context", 0)) < 30000:
            raise RuntimeError("test profile needs at least 30K context")
        for child in ("home", "cache", "tmp"):
            (self.home/child).mkdir(mode=0o700)
        # The HTTP wrapper can reap a lost child with its engine's exact path.
        # Never let the test share that path with a production process.
        self.exe = self.home/"strata"
        shutil.copy2(args.exe, self.exe)
        self.env = {
            "HOME": str(self.home/"home"), "XDG_CACHE_HOME": str(self.home/"cache"),
            "TMPDIR": str(self.home/"tmp"), "PATH": "/usr/local/cuda-13.2/bin:/usr/bin:/bin",
            "CUDA_VISIBLE_DEVICES": "0", "STRATA_HOME": str(self.home/"home"),
            "STRATA_OOMD_PACER": "0", "PYTHONDONTWRITEBYTECODE":"1",
        }

    def timeout(self, ceiling):
        left = self.deadline-time.monotonic()
        if left < 8:
            raise TimeoutError("test window expired")
        return min(left, ceiling)

    @contextlib.contextmanager
    def engine(self, arm, tier):
        self.case = self.home/arm
        self.case.mkdir(mode=0o700)
        cfg = self.case/"config.json"
        pairs = {**self.tpl_flags, **PAIRS, "--conversation-spill-dir": str(tier)}
        options = [item for pair in pairs.items() for item in pair]
        options += ["--conversation-spill-persist", "--deterministic"]
        cfg.write_text(json.dumps(dict(exe=str(self.exe), cwd=str(self.case), args=options,
            tokenizer=self.source["tokenizer"], model_name=self.model, arch="qwen4", backend="cuda",
            parallel=1, gpu="0", log=str(self.case/"engine.log"),
            env={"STRATA_SESSION_READ": "sync", "STRATA_SESSION_SCOPE": "pr8512-reclaim",
                 "STRATA_MEM_CREDIT_INACTIVE": "1", "STRATA_NO_ARENA_THP": "1"})))
        cmd = [str(self.a.python), "-B", "-I", str(self.a.server), "--engine", "strata", "--config", str(cfg),
               "--host", "127.0.0.1", "--port", str(self.a.port), "--offline", "--no-api-key"]
        with (self.case/"server.log").open("w") as out:
            proc = subprocess.Popen(cmd, env=self.env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                end = time.monotonic() + self.timeout(65)
                while time.monotonic() < end:
                    if proc.poll() is not None:
                        raise RuntimeError(f"{arm} server exited early; see its own log")
                    try:
                        with self.http.open(self.base+"/health", timeout=1) as res:
                            if json.load(res)["loaded"]: break
                    except (urllib.error.URLError, TimeoutError):
                        pass
                    time.sleep(.25)
                else:
                    raise TimeoutError(f"{arm} server readiness")
                record("ready", arm=arm)
                yield self.case/"engine.log"
            finally:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGTERM)
                    try:
                        proc.wait(timeout=18)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=4)
                if subprocess.run(["pgrep","-f", f"^{re.escape(str(self.exe))} --serve"],
                                  stdout=subprocess.DEVNULL).returncode == 0:
                    raise RuntimeError("test child still live; stop this test unit before restoring other inference")

    def call(self, arm, tag, mode, lines):
        payload = {"model": self.model, "messages":[{"role":"user","content":inventory(tag,mode,lines)}],
                   "temperature":0,"max_tokens":8,"stream":True,"stream_options":{"include_usage":True},
                   "chat_template_kwargs":{"enable_thinking":False}}
        req=urllib.request.Request(self.base+"/v1/chat/completions",headers={"Content-Type":"application/json"},
                                    data=json.dumps(payload).encode())
        begin=time.monotonic()
        first=None
        output={"reasoning_content":"","content":""}
        use=None
        with self.http.open(req, timeout=self.timeout(45)) as r:
            for line in r:
                if not line.startswith(b"data:") or line.strip()==b"data: [DONE]": continue
                d=json.loads(line[5:])
                if "error" in d: raise RuntimeError(f"{arm}/{tag} request error: {d['error']}")
                if d.get("usage") is not None: use=d["usage"]
                for item in d.get("choices") or []:
                    delta=item.get("delta",{})
                    for k in output:
                        if delta.get(k):
                            if first is None: first=time.monotonic()
                            output[k]+=delta[k]
        if first is None or use is None:
            raise RuntimeError(f"{arm}/{tag} missing token or usage")
        result=dict(arm=arm,tag=tag,mode=mode,context=use["prompt_tokens"],
                    reused=use.get("prompt_tokens_details",{}).get("cached_tokens",0),
                    ttft_ms=round((first-begin)*1000,1),
                    output=hashlib.sha256(json.dumps(output,sort_keys=True).encode()).hexdigest()[:16])
        record("request",**result)
        return result

    def run(self):
        cg=cgroup_path(self.a.unit)
        active=subprocess.check_output(["nvidia-smi", "--id=0", "--query-compute-apps=pid",
                                      "--format=csv,noheader,nounits"],text=True,timeout=5)
        if active.strip():
            raise RuntimeError("GPU 0 has an active compute process; no test started")
        seed=self.home/"pristine-tier"
        seed.mkdir(mode=0o700)
        with self.engine("seed",seed):
            result=self.call("seed","ALFA","seed",880)
            if result["context"] < 20000 or result["reused"] != 0:
                raise RuntimeError("invalid cold fixture")
        files=sorted(seed.rglob("*.session"))
        if len(files)!=1:
            raise RuntimeError("fixture expected one closed, durable SSD snapshot")
        manifest=disk_artifacts(seed)
        if len(manifest)!=2 or not any(name.endswith(".meta") for name in manifest):
            raise RuntimeError("fixture expected one committed snapshot/index pair")
        record("seed_snapshot", size_mib=round(files[0].stat().st_size/MIB,1))
        cases={}
        refusal=False
        for name in ("control","pressure"):
            tier=self.home/(name+"-tier")
            shutil.copytree(seed,tier)
            if disk_artifacts(tier)!=manifest:
                raise RuntimeError(f"{name}: copied SSD fixture differs from seed")
            with self.engine(name,tier) as log:
                self.call(name,"BRAVO","warm",390)
                self.call(name,"CHARLIE","warm",390)
                self.call(name,"DELTA","sentinel",0)   # park C; A never lived in this process
                warmed=log.read_text(errors="replace")
                if not re.search(r"\bparked [0-9]+ tokens.*\bparked=2\b",warmed):
                    raise RuntimeError(f"{name}: did not get two parked B/C images")
                if "1 conversation adopted from the last run" not in warmed:
                    raise RuntimeError(f"{name}: did not adopt pristine A")
                before=log.stat().st_size
                cap=pressure(self.a.unit,cg,self.a.headroom_mib) if name=="pressure" else contextlib.nullcontext()
                with cap:
                    cases[name]=self.call(name,"ALFA","follow-up",880)
                with log.open() as f:
                    # The logs up to this point are ASCII-controlled test data.
                    f.seek(before)
                    reads=[ln.strip() for ln in f if "conversation cache:" in ln]
                for ln in reads:
                    record("engine",arm=name,line=ln)
                if name=="pressure":
                    refusal=any("not enough RAM to read the SSD snapshot" in ln for ln in reads)
                    record("pressure_observation",explicit_refusal=refusal,
                           source_cgroup=any("source cgroup" in ln or "source: cgroup" in ln for ln in reads))
        control, limited = cases["control"], cases["pressure"]
        if control["reused"] <= 0:
            raise RuntimeError("invalid control: matching prefix did not read from SSD")
        record("comparison",same_output=control["output"]==limited["output"],
               control_reused=control["reused"],pressure_reused=limited["reused"],
               refusal_reproduced=refusal and limited["reused"]==0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for path in ("exe","profile","work","server"):
        p.add_argument("--"+path,type=lambda v:Path(v).expanduser().resolve(),required=True)
    # Resolving this symlink would escape a virtualenv's site-packages.
    p.add_argument("--python",type=lambda v:Path(v).expanduser().absolute(),required=True)
    p.add_argument("--unit",required=True)
    p.add_argument("--port",type=int,default=18092)
    p.add_argument("--headroom-mib",type=int,default=200,metavar="0..256")
    a=p.parse_args()
    if not 0<=a.headroom_mib<=256:
        p.error("--headroom-mib must be between 0 and 256")
    if not a.work.is_dir() or any(a.work.iterdir()) or a.port < 1024:
        p.error("--work must be an empty private directory and port unprivileged")
    if a.work.stat().st_mode & 0o077:
        p.error("--work must not grant group or other access")
    return Probe(a).run()


if __name__=="__main__":
    main()
