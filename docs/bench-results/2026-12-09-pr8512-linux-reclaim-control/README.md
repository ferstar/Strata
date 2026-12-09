# #8512: Linux restore-side reclaim control

This is a test harness, not a cache behavior change. It asks whether a durable
A snapshot is refused while B and C are parked in RAM. A second process starts
from the same SSD snapshot and index, with the same B/C workload and limits.
Only its own cgroup's soft limit changes before A returns. The harness checks
the input snapshot and index digests independently for both arms.

## Run on an idle test GPU

Use Linux cgroup v2, Python 3, and a single-GPU build of the
[#8512 head](https://github.com/Niko1221/Strata/pull/8512)
`15c7dfb78c5e7d5f70d1190f3bdf4a18b1270a6a` with OpenSSL.
This run used CUDA 13.2, `STRATA_ENABLE_CUDA=ON`, `STRATA_GEOMETRY=q4_lite`,
`STRATA_NATIVE_EXPERTS=ON`, `STRATA_Q6K_EXPERTS=ON`,
`STRATA_NVME_L3=ON` and `CMAKE_CUDA_ARCHITECTURES=89-real` on a 4090 D 24 GB.
Use another architecture when building for a different card. The run used a
read-only Qwen4-35B-A3B GSQ-RCO-IQ3_S pack with its matching MTP weights, `--spec 2`,
and int8 K/V. A text-only Strata config must specify absolute model/tokenizer
paths and at least a 30K context. Use a Python environment that can run the
source checkout's Terminal server with its tokenizer dependencies.

Run the probe inside a disposable, bounded systemd unit named
`strata8512-reclaim-<8 hex digits>.service` on a **dedicated idle GPU host**.
Set a finite `MemoryMax` with enough space for this model (the run used 80 GiB),
leave `MemoryHigh=infinity`, and allow its service account to change the runtime
`MemoryHigh` of that test unit only. Do not point the probe at a running service
or real cache. It does not stop, retune or start other services. It checks GPU 0
for active compute processes, copies the engine to a unique local path, binds
to 127.0.0.1, and uses only a new mode-0700 work directory.

Example command **inside the disposable unit**, with your own paths:

```sh
python3 terminal/tools/pr8512_reclaim_probe.py \
  --exe /test/build/strata \
  --server /test/source/terminal/serve/server.py \
  --python /test/venv/bin/python \
  --profile /test/model-only.json \
  --work /test/empty-private-nvme-dir \
  --unit strata8512-reclaim-abcd1234.service
```

The test emits JSON Lines with cache hits and read-admission messages. It
restores the test unit's soft limit after the pressured request, even if the
request throws. Use the service's runtime/cgroup timeout as a separate
bound on hangs. The probe creates a new fixture, not a copy of user prompts.

## Observed control run

On the exact unmodified build above, A's request was 24,685 tokens, with a
682.7 MiB SSD snapshot. B and C were both parked before A returned. Both
independent arms reused 21,156 tokens, with the same HTTP output. The pressured
arm set the test-only soft limit to target 712 MiB of available memory **before**
the read. The real read guard did not refuse: it samples after releasing idle
pool memory, so a pre-read cgroup estimate does not establish its headroom.
This run did not reproduce a memory-admission miss. It does not validate LRU
reclaim, a performance improvement, or behavior at 690K/1M context.

Do not treat a failed RAM park as a failed SSD write, or a successful
copy as proof of eligibility to evict another conversation. A future
reclaim experiment needs an observed refusal at the guard, then proof that
active/pinned/fallback state is kept, a failed spill does not discard the
last usable copy, and reclaim stops when a new sample shows no progress.
