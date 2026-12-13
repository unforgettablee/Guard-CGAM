"""Run one public VibeMemBench task with the frozen matched Agent policies."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pyarrow.parquet as parquet
import yaml


PUBLIC_COLUMNS = ["instance_id", "language", "repo", "image_name", "problem_statement"]
WORKFLOW = (
    "Work offline in this checkout. Use local source and tests as the reference. "
    "Verify reproductions load the edited checkout, including packages under src/. "
    "Check the reported edge case and a previously working case before submitting.\n\n"
)


def read_instance(dataset: Path, instance: str) -> dict:
    table = parquet.read_table(dataset, columns=PUBLIC_COLUMNS, filters=[("instance_id", "=", instance)])
    if table.num_rows != 1:
        raise ValueError("Expected exactly one matching public task")
    row = table.to_pylist()[0]
    for key in ("instance_id", "language"):
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", row[key]):
            raise ValueError(f"Invalid {key}")
    if not row["image_name"] or row["image_name"].startswith("-"):
        raise ValueError("Invalid image name")
    return row


def configure(config, repo, *, guarded, seed, memory, block_template):
    """Match the original experiment, including its checkout-corrected control."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_][A-Za-z0-9_.-]*", repo):
        raise ValueError("Invalid repository name")
    checkout = "/" + repo.split("/")[1]
    template = config["agent"]["instance_template"]
    marker = "## Recommended Workflow"
    if template.count("/testbed") != 1 or template.count(marker) != 1:
        raise ValueError("The bundled SWE-bench template has changed")
    template = template.replace("/testbed", checkout)
    if guarded:
        template = template.replace(marker, WORKFLOW + marker, 1)
    if memory is not None:
        memory = memory.strip()
        if not memory or re.search(r"{%[-+]?\s*endraw\b|{{task}}|</?relevant_experiences>", memory, re.I):
            raise ValueError("Empty memory or invalid memory delimiters")
        block = block_template.format(experience=memory)
        template = "{% raw %}" + block + "{% endraw %}" + template

    config["agent"].update(
        agent_class="guarded_agent.GuardedAgent" if guarded else "default",
        instance_template=template, step_limit=250, cost_limit=3.0,
    )
    config["environment"].update(
        cwd=checkout, run_args=["--rm", "--network=none", "--pull=never"], container_timeout="24h",
    )
    config["model"]["model_kwargs"].update(temperature=0.5, seed=seed)
    return config


def run(config, row, output):
    from minisweagent.agents import get_agent
    from minisweagent.models import get_model
    from minisweagent.run.benchmarks.swebench import get_sb_environment

    checkout = config["environment"]["cwd"]
    actual = subprocess.check_output(
        ["docker", "run", "--pull=never", "--network=none", "--rm", "--read-only",
         "--entrypoint", "git", row["image_name"], "-C", checkout, "rev-parse", "--show-toplevel"],
        timeout=30, text=True,
    ).strip()
    if actual != checkout:
        raise RuntimeError(f"Image checkout {actual!r} does not match {checkout!r}")

    model = get_model(config=config["model"])
    output.parent.mkdir(parents=True, exist_ok=False)
    config["agent"]["output_path"] = output
    environment = get_sb_environment(config, row)
    try:
        agent = get_agent(model, environment, config["agent"])
        result = agent.run(row["problem_statement"])
    finally:
        environment.cleanup()
    status = result.get("exit_status")
    print(json.dumps({"exit_status": status, "trajectory": str(output)}))
    return 0 if status in {"Submitted", "LimitsExceeded"} else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vmb-root", required=True, type=Path, help="Upstream VibeMemBench checkout")
    parser.add_argument("--instance", required=True, help="One exact instance_id in benchmark/test.parquet")
    parser.add_argument("--model", help="LiteLLM model name with provider prefix, required for inference")
    parser.add_argument("--policy", choices=["standard", "guarded"], default="standard")
    parser.add_argument("--method", choices=["base", "cgam_v2"], default="base")
    parser.add_argument("--memory-root", type=Path, help="Parent of the cgam_v2 directory")
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Check inputs without Docker or inference")
    args = parser.parse_args(argv)
    if not args.dry_run and not args.model:
        parser.error("--model is required unless --dry-run is set")
    root = args.vmb_root.resolve()
    if not (root / "scripts" / "run_agent.py").is_file():
        parser.error("--vmb-root must point at the upstream VibeMemBench checkout")
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(root / "mini-swe-agent" / "src"),
                    str(root / "scripts")]
    os.environ.update(MSWEA_COST_TRACKING="ignore_errors", HF_DATASETS_OFFLINE="1",
                      HF_HUB_OFFLINE="1", LITELLM_LOCAL_MODEL_COST_MAP="True")
    import run_agent
    from minisweagent.agents import get_agent_class

    row = read_instance(root / "benchmark" / "test.parquet", args.instance)
    language = row["language"]
    memory = None
    if args.method == "cgam_v2":
        folder = args.memory_root or root / "outputs" / "memory"
        memory = (folder / args.method / language / args.instance / "memory.txt").read_text(encoding="utf-8")
    config = configure(
        yaml.safe_load(run_agent.DEFAULT_SWEBENCH_CONFIG.read_text(encoding="utf-8")),
        row["repo"], guarded=args.policy == "guarded", seed=args.seed, memory=memory,
        block_template=run_agent._EXPERIENCE_BLOCK_TEMPLATE,
    )
    config["model"]["model_name"] = args.model
    # LiteLLM resolves credentials from the provider environment. Never put them in the trajectory config.
    agent_class = get_agent_class(config["agent"]["agent_class"])
    directory = args.output_root / args.policy / language / args.instance / args.method / f"seed{args.seed}"
    output = directory / f"{args.instance}.traj.json"
    if args.dry_run:
        print(json.dumps({"agent": agent_class.__name__, "method": args.method, "seed": args.seed,
                          "checkout": config["environment"]["cwd"], "trajectory": str(output)}))
        return 0
    if directory.exists():
        parser.error(f"Seed directory already exists: {directory}. Use a fresh --output-root.")
    return run(config, row, output)


if __name__ == "__main__":
    raise SystemExit(main())

