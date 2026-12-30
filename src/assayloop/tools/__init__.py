"""Stage 2: Tool admission audits, stereoisomer enumeration, sanitization, and pre-run APIs.

This package intentionally keeps top-level imports free of heavy scientific libraries so
local lightweight Windows environments can run schema, gate, sanitizer, and report checks.
"""

from assayloop.tools.gates import (
    align_scores_higher_is_better,
    build_cpu_pruning_manifest,
    compute_pairwise_positive_spearman,
    estimate_prerun_cu_budget,
    evaluate_checkpoint1,
    evaluate_direct_overlap_gate,
    evaluate_failure_rate_gate,
    evaluate_reproducibility_gate,
    evaluate_runtime_gate,
    select_redundant_pruning,
)
from assayloop.tools.reporting import render_stage2_audit_markdown, write_stage2_audit_reports
from assayloop.tools.sanitizer import (
    audit_tool_output_bundle,
    build_forbidden_token_set,
    sanitize_pdb_whitelist,
    scan_text_for_leaks,
    strip_cif_headers,
    strip_sdf_header,
)
from assayloop.tools.schema import (
    CORE_SCORE_COLUMNS,
    FORBIDDEN_LABEL_COLUMNS,
    LABEL_FREE_GT_COLUMNS,
    SANITIZER_BLACKLIST_COLUMNS,
    LabelFreeMolecule,
    ToolOutputBundle,
    ToolScoreRow,
    load_dev_train_inchikeys,
    load_label_free_pool,
    load_sanitizer_blacklist_tokens,
    read_tool_output_bundle,
    write_tool_output_bundle,
)

__all__ = [
    "CORE_SCORE_COLUMNS",
    "FORBIDDEN_LABEL_COLUMNS",
    "LABEL_FREE_GT_COLUMNS",
    "SANITIZER_BLACKLIST_COLUMNS",
    "LabelFreeMolecule",
    "ToolOutputBundle",
    "ToolScoreRow",
    "align_scores_higher_is_better",
    "audit_tool_output_bundle",
    "build_cpu_pruning_manifest",
    "build_forbidden_token_set",
    "compute_pairwise_positive_spearman",
    "estimate_prerun_cu_budget",
    "evaluate_checkpoint1",
    "evaluate_direct_overlap_gate",
    "evaluate_failure_rate_gate",
    "evaluate_reproducibility_gate",
    "evaluate_runtime_gate",
    "load_dev_train_inchikeys",
    "load_label_free_pool",
    "load_sanitizer_blacklist_tokens",
    "read_tool_output_bundle",
    "render_stage2_audit_markdown",
    "sanitize_pdb_whitelist",
    "scan_text_for_leaks",
    "select_redundant_pruning",
    "strip_cif_headers",
    "strip_sdf_header",
    "write_tool_output_bundle",
    "write_stage2_audit_reports",
]
