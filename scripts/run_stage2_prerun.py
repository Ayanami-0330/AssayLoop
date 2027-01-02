"""Thin CLI orchestrator for Stage 2 full pre-run sharding, resume, merge, and Gate 1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from assayloop import load_data_paths, load_pilot_tools
from assayloop.tools.adapters.base import select_stratified_smoke_subset
from assayloop.tools.prerun import (
    build_deterministic_shards,
    count_lead_shards,
    evaluate_sub100_gate1_decision,
    export_t1_boltz2_conf,
    merge_prerun_shards,
    migrate_t5_smoke_to_formal,
    run_prerun_shards,
)
from assayloop.tools.schema import load_label_free_pool


def _load_stereo_map(paths: Any, task_id: str) -> dict[str, dict[str, Any]]:
    stereo_path = paths.reports / "stage2_audit" / "stereo_census.json"
    if not stereo_path.is_file():
        return {}
    raw = json.loads(stereo_path.read_text(encoding="utf-8"))
    return dict(raw.get(task_id, {}))


def _prepare_shards(
    paths: Any,
    tools_cfg: dict[str, Any],
    task_id: str,
    target_isomers: int,
    lead_sub100: bool,
) -> tuple[list[Any], dict[str, dict[str, Any]], list[list[Any]], list[str]]:
    pool = load_label_free_pool(paths.private_gt, task_id, include_cluster_key=True)
    stereo_map = _load_stereo_map(paths, task_id)
    lead_keys: list[str] = []
    if lead_sub100:
        sub100 = select_stratified_smoke_subset(
            pool,
            sample_size=int(tools_cfg["smoke_test"]["redundancy_sample_size"]),
            seed=int(tools_cfg["smoke_test"]["stratification_seed"]),
        )
        lead_keys = [mol.inchikey_27 for mol in sub100]
    shards = build_deterministic_shards(
        pool, stereo_map, target_isomers_per_shard=target_isomers, lead_inchikeys=lead_keys
    )
    return pool, stereo_map, shards, lead_keys


def _handle_gate1(args: argparse.Namespace, paths: Any, tools_cfg: dict[str, Any]) -> int:
    _, _, shards, lead_keys = _prepare_shards(
        paths, tools_cfg, args.task, args.target_isomers_per_shard, lead_sub100=True
    )
    lead_count = count_lead_shards(shards, lead_keys)
    shards_root = args.shards_root or (paths.root / "_prerun_shards")
    cand_dirs = [shards_root / args.task / args.tool / f"shard_{i:04d}" for i in range(lead_count)]
    decision = evaluate_sub100_gate1_decision(
        reference_bundle_dir=paths.tool_outputs / args.task / args.ref_tool,
        candidate_bundle_dirs=cand_dirs,
        ref_direction=str(tools_cfg["tools"][args.ref_tool]["score_direction"]),
        cand_direction=str(tools_cfg["tools"][args.tool]["score_direction"]),
        sub100_inchikeys=lead_keys,
        threshold=float(tools_cfg["gates"]["redundancy"]["positive_spearman_threshold"]),
    )
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    return 0


def _dispatch_action(args: argparse.Namespace, paths: Any, tools_cfg: dict[str, Any]) -> int:
    if args.migrate_t5:
        print(json.dumps(migrate_t5_smoke_to_formal(paths=paths, tools_cfg=tools_cfg), indent=2))
        return 0
    if args.export_t1_boltz2_conf:
        if args.aff_predictions_dir is None:
            raise ValueError("--aff-predictions-dir is required with --export-t1-boltz2-conf.")
        res = export_t1_boltz2_conf(
            paths=paths, tools_cfg=tools_cfg, aff_predictions_root=args.aff_predictions_dir,
            isomers_by_key=_load_stereo_map(paths, "t1_mmp8"),
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.check_gate1_sub100:
        return _handle_gate1(args, paths, tools_cfg)
    if not args.task or not args.tool:
        raise ValueError("--task and --tool are required for shard operations.")
    pool, stereo_map, shards, lead_keys = _prepare_shards(
        paths, tools_cfg, args.task, args.target_isomers_per_shard, bool(args.lead_sub100)
    )
    if args.plan_shards:
        plan = {
            "task_id": args.task, "tool_id": args.tool,
            "n_molecules": len(pool), "n_shards": len(shards),
            "lead_shards": count_lead_shards(shards, lead_keys),
            "shard_sizes_mols": [len(s) for s in shards],
        }
        print(json.dumps(plan, indent=2))
        return 0
    shards_root = args.shards_root or (paths.root / "_prerun_shards")
    if args.run_tool:
        res = run_prerun_shards(
            paths=paths, tools_cfg=tools_cfg, task_id=args.task, tool_id=args.tool,
            shards=shards, isomers_by_key=stereo_map, shards_root=shards_root,
            shard_start=args.shard_start, shard_end=args.shard_end,
            work_root=args.work_root,
            export_paired_conf_shards=bool(args.export_paired_conf_shards),
        )
        print(json.dumps(res, indent=2))
        return 0
    res = merge_prerun_shards(
        paths=paths, tools_cfg=tools_cfg, task_id=args.task, tool_id=args.tool,
        expected_molecules=pool, shards_root=shards_root, n_shards=len(shards),
    )
    print(json.dumps(res, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run AssayLoop Stage 2 full pre-run operations.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--migrate-t5", action="store_true")
    mode.add_argument("--plan-shards", action="store_true")
    mode.add_argument("--run-tool", action="store_true")
    mode.add_argument("--merge-tool", action="store_true")
    mode.add_argument("--check-gate1-sub100", action="store_true")
    mode.add_argument("--export-t1-boltz2-conf", action="store_true")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--tool", type=str, default=None)
    parser.add_argument("--ref-tool", type=str, default="unidock_vina")
    parser.add_argument("--target-isomers-per-shard", type=int, default=50)
    parser.add_argument("--lead-sub100", action="store_true")
    parser.add_argument("--shard-start", type=int, default=0)
    parser.add_argument("--shard-end", type=int, default=None)
    parser.add_argument("--shards-root", type=Path, default=None)
    parser.add_argument("--work-root", type=Path, default=None)
    parser.add_argument("--export-paired-conf-shards", action="store_true")
    parser.add_argument("--aff-predictions-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = load_data_paths(data_root=args.data_root)
    return _dispatch_action(args, paths, load_pilot_tools())


if __name__ == "__main__":
    raise SystemExit(main())
