# Guard-CGAM

**Guard v3** manages the agent's working context and flags repeated actions. **CGAM v2** retrieves evidence from earlier issues in the same repository. The two switches support four matched comparisons on VibeMemBench.

[Run the experiment](guard_v3/README.md) · [Guard](guard_v3/guarded_agent.py) · [Memory](guard_v3/memory_systems/cgam_v2.py) · [Tests](guard_v3/tests) · [Dependencies](requirements.txt)

| Agent policy | No memory | One retrieved experience |
| --- | --- | --- |
| Default | Standard + Base | Standard + CGAM v2 |
| Guard v3 | Guard v3 + Base | Guard v3 + CGAM v2 |

The frozen experiment covers 111 tasks per condition. Scoring was still in progress at release. The SWE-bench results below belong to the earlier CODEM study.

```bash
git clone --branch guard-v3-cgam-v2 https://github.com/unforgettablee/Guard-CGAM.git
cd Guard-CGAM
```

See the [setup guide](guard_v3/README.md#installation) for the required upstream checkout and the offline smoke test. The original CODEM installation uses its own environment.

---

# CODEM: Cognitive Dimension-Aware Experience Memory for Code Agents

CODEM is a training-free experience-memory framework for software-engineering agents. It organizes completed debugging trajectories along two coordinates:

- **Cognitive dimension:** Causal, Contrastive, Strategic, and Environment
- **Abstraction level:** Trajectory, Workflow, Summary, and Insight

The same coordinates are retained during memory construction, query profiling, embedding retrieval, dimension-conditioned scoring, admission, and prompt injection. This makes the reasoning role of an experience explicit instead of storing each task as a single undifferentiated record.

> **Status.** This repository contains the research implementation and sequential evaluation pipeline used in the CODEM study. The reported results are observations from one fixed 100-task SWE-bench Verified stream per condition; they should not be interpreted as leaderboard or statistically conclusive claims.

## Overview

<p align="center">
  <img src="images/overreview.svg" alt="Comparison of flat experience reuse and CODEM" width="92%">
</p>

Conventional experience reuse commonly embeds a complete trajectory or a flat lesson and retrieves it with one similarity signal. CODEM instead:

1. summarizes the verified execution trajectory;
2. extracts supported memories into a cognitive-dimension-by-abstraction-level matrix;
3. stores separate task-key and cognitive embeddings;
4. profiles a new issue in the same cognitive vocabulary;
5. retrieves candidates through task and cognitive embedding channels;
6. scores candidates with a rubric determined by their cognitive dimension;
7. admits a bounded number of concrete memories; and
8. attaches all matching Insight entries from the same source task and cognitive dimension.

At sequential round \(t\), only memories produced by rounds \(1,\ldots,t-1\) are accessible. The current task and future outcomes never enter the retrieval pool.

## Architecture

<p align="center">
  <img src="images/architecture.svg" alt="End-to-end CODEM architecture" width="100%">
</p>

### Cognitive memory matrix

| Dimension | Reasoning function |
|---|---|
| **Causal** | Connects an observed failure, its mechanism, and the effect of a repair |
| **Contrastive** | Records successful and rejected alternatives and their applicability boundary |
| **Strategic** | Captures exploration order, decision criteria, and repair procedure |
| **Environment** | Preserves repository structure, tool behavior, configuration constraints, and project conventions |

| Level | Intended granularity |
|---|---|
| **Trajectory** | Concrete evidence tied to the original execution |
| **Workflow** | Reusable diagnostic or repair procedure |
| **Summary** | Condensed task-level knowledge |
| **Insight** | More transferable principle derived from the task |

The cross product yields 16 possible cells. A trajectory is not required to populate every cell; unsupported cells remain empty.

### Memory construction

Construction uses five memory-side LLM calls for each admitted trajectory:

1. one structured trajectory summary; and
2. one extraction call for each of the four abstraction levels.

Each stored entry contains its dimension, level, source task, cognitive abstract, and concrete anchors such as paths, functions, commands, or error signatures. Successful and failed trajectories can both contribute memory.

### Cognitively conditioned retrieval

For a query \(q\) and memory \(m_i\), CODEM computes:

\[
s_i^{\mathrm{task}}=\cos(e(q),e_{\mathrm{key}}(m_i)), \qquad
s_i^{\mathrm{cog}}=\cos(e(z(q)),e_{\mathrm{cog}}(m_i)).
\]

The two channels are fused for candidate generation:

\[
s_i=\alpha_{\mathrm{dual}}s_i^{\mathrm{task}}
+ (1-\alpha_{\mathrm{dual}})s_i^{\mathrm{cog}}.
\]

The top \(N\) candidates are then scored in one batched LLM call. Causal, Contrastive, Strategic, and Environment memories use different applicability rubrics. The reported full-matrix operating point retrieves \(N=10\) candidates, admits at most \(K=1\) concrete memory, and uses the zero-floor top-one setting \((\tau_{\mathrm{floor}},\lambda_\tau)=(0,0)\). This setting retains the batch-dependent threshold computation but admits the highest-scoring candidate whenever its score is nonnegative. If a concrete Trajectory, Workflow, or Summary entry is admitted, CODEM attaches all available Insight entries indexed by the same source task and cognitive dimension. More than one Insight may therefore be attached when multiple matching entries exist. Because \(K=1\), pairwise interaction selection is inactive in this operating point.

## Preliminary Results

All methods below use the same fixed 100-task SWE-bench Verified sample, sorted task order, seed 42, mini-SWE-agent scaffold, and 150-step limit. DeepSeek-V4-Pro is the primary task-execution backbone. GPT-5.6-Terra is an additional cross-backbone evaluation. Memory construction and retrieval use DeepSeek-V4-Flash in the DeepSeek experiments and the corresponding Terra model in the Terra experiments.

| Method | DeepSeek-V4-Pro | GPT-5.6-Terra |
|---|---:|---:|
| No Memory | 73/100 | 72/100 |
| Sequential MTL-style Memory | **77/100** | 70/100 |
| ExpeL | 76/100 | 67/100 |
| SWE-Exp | 75/100 | **75/100** |
| **CODEM** | 76/100 | 72/100 |

CODEM changes individual task outcomes even when the aggregate difference is small:

- **DeepSeek-V4-Pro:** 9 recoveries and 6 regressions relative to No Memory; two-sided exact McNemar \(p=.607\).
- **GPT-5.6-Terra:** 7 recoveries and 7 regressions relative to No Memory; two-sided exact McNemar \(p=1.000\).

These paired results do not establish a statistically reliable directional improvement. They show that retrieved experience can both recover baseline failures and induce negative transfer. Repeated runs, additional task orders, and held-out configuration selection are needed for stronger claims.

Selected DeepSeek-V4-Pro operating points further illustrate that memory representation and admission jointly affect behavior:

| Configuration | Resolved | Tasks receiving memory |
|---|---:|---:|
| Full matrix, zero-floor top-one | 76/100 | 99% |
| Thresholded reference | 72/100 | 44% |
| Passed-only memory | 71/100 | 35% |
| Without reranking | 73/100 | 49% |
| Without matched Insight | 69/100 | 36% |
| Without Causal | 76/100 | 55% |
| Without Contrastive | 75/100 | 41% |

Conditional performance on memory-injected tasks is selection-biased and is therefore treated as descriptive, not as the causal effect of memory.

## Repository Layout

```text
.
├── harbor/
│   ├── adapters/swebench/          # SWE-bench task conversion
│   ├── configs/experiments/        # Sequential experiment YAML files
│   ├── experiments/                # Memory extraction and retrieval logic
│   ├── compare_ablation.py         # Aligned task-level comparison
│   ├── pull_images.py              # Container-image preparation
│   └── run_tasks.py                # Sequential experiment runner
├── images/                         # README and paper figures
├── mini-swe-agent-main/            # Agent scaffold
├── scripts/                        # Environment setup helpers
└── src/mtl/                        # Memory representation and CLI package
```

## Requirements

- Linux, or Windows with WSL2
- Docker Engine or Docker Desktop with WSL integration
- Python 3.12
- Git
- [`uv`](https://docs.astral.sh/uv/)
- Access to an OpenAI-compatible model endpoint

SWE-bench containers assume an x86 Linux environment. Other host architectures may require compatible images.

## Installation

```bash
git clone https://github.com/unforgettablee/Guard-CGAM.git
cd Guard-CGAM

curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12
source .venv/bin/activate

uv pip install -e ".[harbor]"
uv pip install -e mini-swe-agent-main
```

Confirm that Docker is available before preparing the benchmark:

```bash
docker version
docker run --rm hello-world
```

On WSL2, enable Docker Desktop's WSL integration or configure Docker Engine inside the distribution. If Docker requires root, add the current user to the `docker` group and start a new shell before continuing.

## Prepare SWE-bench Verified

Generate the Harbor task directories:

```bash
python harbor/adapters/swebench/run_adapter.py \
  --all \
  --limit 500 \
  --task-dir harbor-tasks/swebench-verified \
  --overwrite
```

Copy the mini-SWE-agent template into the generated tasks and pull the required images:

```bash
bash scripts/setup_mini_swe_agent.sh setup
python harbor/pull_images.py
```

The first setup can take substantial time and disk space because it downloads repositories and builds or pulls task containers.

## Configure Model Access

Set model credentials in the shell or a local untracked environment file:

```bash
export API_KEY="<your-api-key>"
export BASE_URL="<openai-compatible-base-url>"
export MODEL="<task-execution-model>"
export EXTRACT_MODEL="<memory-construction-model>"
```

`MODEL` controls the code agent. `EXTRACT_MODEL` controls trajectory summarization, matrix extraction, query profiling, and candidate scoring. Model identifiers must match the selected provider.

> **Security:** never commit API keys, access tokens, or provider credentials. The repository and documentation should contain placeholders only.

## Run Experiments

The sequential runner accepts either a configuration name from `harbor/configs/experiments/` or a YAML path.

### Validate a configuration

```bash
python harbor/run_tasks.py \
  --pipeline e2_full_all_experiences \
  --start 0 \
  --end 100 \
  --dry-run
```

### No-memory baseline

```bash
python harbor/run_tasks.py \
  --pipeline e7_no_memory \
  --start 0 \
  --end 500 \
  --ak step_limit=150 \
  --force-build
```

### Thresholded CODEM reference

```bash
python harbor/run_tasks.py \
  --pipeline e2_full_all_experiences \
  --start 0 \
  --end 500 \
  --ak step_limit=150 \
  --force-build
```

### Sequential MTL-style baseline

```bash
python harbor/run_tasks.py \
  --pipeline e6_mtl_original \
  --start 0 \
  --end 500 \
  --ak step_limit=150 \
  --force-build
```

### Reported full-matrix operating point

The reported CODEM result uses the same full matrix and all-trajectory memory source as the thresholded reference, with the following retrieval settings:

```yaml
only_passed: false
excluded_dimensions: []
excluded_levels: []

retrieval_config:
  features:
    use_cognitive_rerank: true
    use_llm_synergy: false
    use_synergy_selection: false
    retrieval_source: cognitive
  weights:
    alpha_dual_task: 0.7
    alpha_semantic: 0.5
    alpha_cognitive: 0.5
  retrieval:
    top_n_candidates: 10
    top_k: 1
    min_memories: 0
  threshold:
    score_threshold_floor: 0.0
    score_threshold_std: 0.0
```

Use a distinct `pool_dir` and `jobs_dir` for every condition. All sequential memory runs must begin with an empty pool.

## Interrupted Runs and Checkpoint Recovery

Do not restart an interrupted stateful experiment from an arbitrary task while retaining a pool produced by a different history. To preserve the sequential protocol:

1. restore the memory-pool checkpoint saved immediately before the interrupted task;
2. remove any incomplete outcome for that task;
3. rerun the interrupted task; and
4. rerun every later task so that subsequent memories derive from the corrected trajectory.

This is the recovery procedure used for the completed full-matrix run.

## Compare Conditions

Each run writes a `sequential_summary.json` beneath its configured `jobs_dir`. Compare one or more conditions against an aligned baseline with:

```bash
python harbor/compare_ablation.py \
  --baseline path/to/no_memory/sequential_summary.json \
  --experiments \
    path/to/CODEM/sequential_summary.json \
    path/to/mtl/sequential_summary.json \
  --output-dir comparisons/
```

The comparison output includes aligned pass rates and per-task PASS/FAIL changes. For statistical analysis, use only tasks with a valid binary outcome in both paired conditions and report recoveries, regressions, and the two-sided exact McNemar test.

## Output Directories

- `jobs/sequential/<condition>/`: agent trajectories, verifier outcomes, and sequential summaries
- `memories/sequential-pool-<condition>/`: persistent memory pools
- `comparisons/`: optional aligned comparison reports

Keep results and memory pools for different conditions separate. Reusing a pool across conditions invalidates the comparison.

## Reproducibility Notes

- The evaluation sample contains 100 SWE-bench Verified tasks selected with seed 42 and processed in sorted identifier order.
- Every condition uses the same task order and a 150-step agent limit.
- A task is resolved only when the official verifier returns reward 1.
- Infrastructure failures remain in the fixed 100-task denominator and should be reported separately.
- A repaired infrastructure failure must be rerun from the preceding memory checkpoint together with all later tasks.
- Most reported conditions contain one stochastic execution of one task order. Small differences should therefore be interpreted cautiously.
- The reported full CODEM pipeline uses approximately five memory-construction calls per completed trajectory and two retrieval-side calls per task after the first. This is training-free, but it is not cost-free.

## Citation

The paper citation will be added after publication. Until then, please cite the repository URL and the project name:

> CODEM: Cognitive Dimension-Aware Experience Memory for Code Agents.

## Acknowledgments

The evaluation pipeline builds on Harbor, mini-SWE-agent, SWE-bench Verified, and the compared memory methods. Please consult the corresponding projects and papers for their licenses and citation requirements.
