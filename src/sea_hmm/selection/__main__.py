import argparse
import json
from pathlib import Path
import re

import torch

from .workflow import collect, prepare, work
from .predictor_sweep import plan, run_stage


def main():
    parser = argparse.ArgumentParser(description="Prepare, run, and collect staged HMM-SEA selection experiments.")
    parser.add_argument("--root", type=Path, required=True, help="artifact directory for a single suite ID")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare", help="resolve the catalog and publish Stage 1 tasks")
    setup.add_argument("--config", type=Path, default=Path("cfg/selection.yaml"))
    setup.add_argument("--profile", choices=("smoke", "production"), default="production")
    worker = commands.add_parser("work", help="work through the ready tasks for the current phase")
    worker.add_argument("--kind", choices=("oracle", "gpu", "all"), default="all")
    worker.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    worker.add_argument("--limit", type=int)
    commands.add_parser("collect", help="reduce complete tasks and publish the next manifest")
    planner = commands.add_parser("predictor-plan", help="show the fixed-candidate sweep size")
    stage = commands.add_parser("predictor-stage", help="run one stage of the fixed-candidate predictor sweep")
    for command in (planner, stage):
        command.add_argument("--config", type=Path, default=Path("cfg/selection.yaml"))
        command.add_argument("--profile", choices=("smoke", "production"), default="production")
    stage.add_argument("role", choices=("prepare", "promote", "benchmark", "report",
                                        *(f"{phase}-{i}" for phase in ("search", "repeat") for i in range(1, 5))))
    stage.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    stage.add_argument("--code-rev")
    stage.add_argument("--scripts-rev")
    stage.add_argument("--jobs", default="")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.command == "prepare":
            state = prepare(root, args.config, args.profile)
        elif args.command == "work":
            if args.device == "cuda" and not torch.cuda.is_available():
                parser.error("CUDA is unavailable on this worker")
            if args.limit is not None and args.limit <= 0:
                parser.error("--limit must be positive")
            state = work(root, args.kind, torch.device(args.device), args.limit)
        elif args.command == "collect":
            state = collect(root)
        elif args.command == "predictor-plan":
            planned = plan(args.config, args.profile)
            state = {"datasets": len({ds["candidate"] for ds in planned["datasets"]}),
                     "cells": len(planned["datasets"]), "search_fits": len(planned["search"]),
                     "repeat_fits": planned["repeat_budget"]}
        else:
            if args.device == "cuda" and not torch.cuda.is_available():
                parser.error("CUDA is unavailable on this worker")
            if args.jobs and not re.fullmatch(r"[a-z0-9-]+=[1-9][0-9]*(?:,[a-z0-9-]+=[1-9][0-9]*)*", args.jobs):
                parser.error("--jobs must encode role=jobid pairs with positive decimal job IDs")
            jobs = dict(term.split("=") for term in args.jobs.split(",")) if args.jobs else {}
            state = run_stage(
                root, args.config, args.profile, args.role.split("-")[0], args.role, torch.device(args.device),
                jobs=jobs, revisions={"code": args.code_rev, "scripts": args.scripts_rev},
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(state, sort_keys=True), flush=True)
    if args.command == "predictor-stage":
        if state["state"] == "requeue":
            raise SystemExit(75)
        if args.role == "report" and state["state"] == "incomplete":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
