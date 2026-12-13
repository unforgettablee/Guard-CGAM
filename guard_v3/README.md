# Guard v3 + CGAM v2

This release contains the agent policy, two memory plugins, a single-task runner and offline tests. It uses the public VibeMemBench data format and the pinned mini-swe-agent checkout. The cluster scheduler, credentials, model weights, benchmark data, caches and generated trajectories stay outside the repository.

| Option | What changes |
| --- | --- |
| `--policy standard` | Runs mini-swe-agent's `DefaultAgent` with the repository checkout corrected in the prompt. |
| `--policy guarded` | Adds Guard v3's workflow guidance, context management, loop detection and review reminders. |
| `--method base` | Supplies no historical experience. The agent can still run tools in the task container. |
| `--method cgam_v2` | Reads one prebuilt experience for the target and places it before the task through the upstream template. |

The two policies share the same model, checkout, seed, action interface and step limit. Compare methods within a policy to measure the effect of memory. Compare policies within a method to measure the effect of the whole Guard intervention, including the workflow text.

## Installation

Use Bash on Linux with Git and Python 3.12. Start at the root of **Guard-CGAM**. Keep this environment separate from the earlier CODEM project. The commands create a sibling checkout for the benchmark.

```bash
python3.12 -m venv .venv-v3
source .venv-v3/bin/activate
git clone --filter=blob:none --sparse https://github.com/AlibabaResearch/DAMO-ConvAI.git ../DAMO-ConvAI
git -C ../DAMO-ConvAI sparse-checkout set VibeMemBench
export VMB_ROOT="$(cd ../DAMO-ConvAI/VibeMemBench && pwd)"
git clone https://github.com/SWE-agent/mini-swe-agent.git "$VMB_ROOT/mini-swe-agent"
git -C "$VMB_ROOT/mini-swe-agent" checkout bc85a45654e6348dcc6e4c5a40ad146ed0bb144d
python -m pip install -r requirements.txt -e "$VMB_ROOT/mini-swe-agent"
cp -n guard_v3/memory_systems/{cgam,cgam_v2}.py "$VMB_ROOT/scripts/memory_systems/"
for f in cgam cgam_v2
do
  cmp "guard_v3/memory_systems/$f.py" "$VMB_ROOT/scripts/memory_systems/$f.py" || exit 1
done
```

Keep the upstream `memory_systems/__init__.py`. If `cmp` reports a difference, use a fresh benchmark checkout. The requirements list records the tested Linux environment. Its `datasets` version requires PyArrow 24 or newer. The legacy CentOS 7 constraints in the upstream memory-only instructions are incompatible with this joint environment.

### Offline tests

After installation the tests use synthetic histories and model responses. They need no dataset, credentials, Docker daemon or inference service.

```bash
PYTHONPATH="$VMB_ROOT/scripts" LITELLM_LOCAL_MODEL_COST_MAP=True \
  python -B -m unittest discover -s guard_v3/tests -v
```

## Build memory

Download [VibeMemBench](https://huggingface.co/datasets/Tongyi-ConvAI/VibeMemBench) separately. Verify that `benchmark/history` contains actual trajectory JSON files and that the target table is present.

```bash
hf download Tongyi-ConvAI/VibeMemBench --repo-type dataset --local-dir "$VMB_ROOT/benchmark"
export IID=adamchainz__flake8-comprehensions-553
export MEM="$VMB_ROOT/outputs/memory-cold"
CGAM_ABLATE=none VMB_CACHE_EXTRACT=0 python "$VMB_ROOT/scripts/run_memory.py" \
  --method cgam_v2 --top-k 1 --max-session-mb 64 --out-root "$MEM" \
  --filter-lang python --limit 1

python guard_v3/run_agent_guard.py --vmb-root "$VMB_ROOT" --instance "$IID" \
  --policy guarded --method cgam_v2 --memory-root "$MEM" --dry-run
```

The dry run validates the selected row, prompt configuration, memory input and agent class without starting Docker or calling a model. Drop `--filter-lang python --limit 1` to build all 111 memories. The upstream builder skips existing outputs. Use a fresh output directory when changing inputs.

### What the cache changes

CGAM v2 admits histories from the same repository with lower issue numbers. It ranks evidence against the problem statement, starting with workspace guidance. Stronger matches can add a file location and, with eligible cached evidence, a short behavioral hint. It returns at most one experience. A cache miss never triggers model inference in v2.

The frozen 111-task input set has 54 workspace, 54 location and 3 mechanism entries. The three mechanism hints depend on existing v1 summaries. A cold run is useful for testing and can differ from the frozen run. To use an existing cache, set `VMB_CACHE_DIR` to the parent of its `cgam/` folder and run the builder with `CGAM_ABLATE=none VMB_CACHE_EXTRACT=1` in a fresh `--out-root`. The cache is not distributed.

Optional v1 extraction uses `--method cgam`, `sentence-transformers==6.3.0`, `all-MiniLM-L6-v2` and the environment variables `VMB_LLM_API_BASE`, `VMB_LLM_API_KEY` and `VMB_LLM_MODEL`. Use a trusted endpoint approved for history data. Regenerated summaries may differ. To check a full build, set `MEM` to its output root and compare the digest below. This hashes stripped UTF-8 memory text in instance ID order.

```bash
python - <<'PY'
import hashlib, os
from pathlib import Path
files = sorted((Path(os.environ["MEM"]) / "cgam_v2").glob("*/*/memory.txt"),
               key=lambda p: p.parent.name)
assert len(files) == len({p.parent.name for p in files}) == 111
digest = lambda b: hashlib.sha256(b).hexdigest()
joined = "".join(digest(p.read_text(encoding="utf-8").strip().encode()) for p in files)
print(digest(joined.encode()))
PY
```

Frozen digest `bce4d83e07b24fdaf05e13af6381d3533557dc220743e11efbaa22fe61f81692`.

## Run a matched task

Use a disposable Docker host suitable for untrusted benchmark code. The solver requires an existing local image and uses `--network=none --pull=never`. The upstream evaluator runs separately and has its own network settings. Review them before evaluation. Pull only trusted task images.

```bash
IMAGE="$(python - <<'PY'
import os, pyarrow.parquet as pq
table = pq.read_table(os.environ["VMB_ROOT"] + "/benchmark/test.parquet",
                      filters=[("instance_id", "=", os.environ["IID"])],
                      columns=["image_name"])
assert table.num_rows == 1
print(table.column(0)[0].as_py())
PY
)"
docker pull "$IMAGE"
```

Configure `OPENAI_API_BASE` (including `/v1`), `OPENAI_API_KEY` and `SERVED_MODEL` in the process environment for a trusted OpenAI-compatible endpoint with tool calling. Use the served model name without its provider prefix. Keep credentials and run artifacts out of Git.

```bash
export RUNS="$VMB_ROOT/outputs/guard-v3-runs"
for policy in standard guarded
do
  for method in base cgam_v2
  do
    python guard_v3/run_agent_guard.py --vmb-root "$VMB_ROOT" --instance "$IID" \
      --policy "$policy" --method "$method" --seed 0 --model "openai/$SERVED_MODEL" \
      --memory-root "$MEM" --output-root "$RUNS" || exit 1
  done
done
```

Each invocation writes `<output-root>/<policy>/<language>/<instance_id>/<method>/seed0/<instance_id>.traj.json`. Existing seed directories are protected against accidental overwrite. For the full matrix, repeat the image preparation and four commands for each distinct `instance_id` in `test.parquet` with matching prebuilt memories. Retain interrupted runs separately and retry only verified infrastructure failures.

## Evaluate and interpret

```bash
for policy in standard guarded
do
  python "$VMB_ROOT/scripts/run_eval.py" --runs-dir "$RUNS/$policy" \
    --image-pool-size 0 --timeout 600
done
```

Read each `eval_summary.csv` with its trajectory. Identify a trial by policy, method, instance and seed. The upstream scanner can omit some exits and accept `LimitsExceeded`. For the frozen comparison, count a solve only for a nonempty `Submitted` patch that passes evaluation. Empty submissions, exhausted budgets and terminal context errors are unsolved. Track infrastructure errors separately until reconciled. Report each arm over the same 111 tasks and compare paired outcomes. A successful runner exit alone says nothing about correctness.

### Reference settings

- Qwen3.8-27B-FP8, 65,536-token model window, prefix caching on, seed 0, temperature 0.5, 250 model calls, configured cost limit 3.0 and a 24-hour container lifetime.
- Guard v3 estimates context pressure at 48,000 tokens and targets 32,000. A model context rejection allows one 16,000-token emergency view within the original call budget. The full transcript remains available for inspection.
- The runner is a portable entry point. Scheduling, operational retries and cluster monitoring are outside this release. No final benchmark score is claimed here.

See [VibeMemBench](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/VibeMemBench) and [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent/tree/bc85a45654e6348dcc6e4c5a40ad146ed0bb144d) for their respective protocols and licenses.
