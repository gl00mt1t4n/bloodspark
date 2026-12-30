#!/usr/bin/env python3
"""Mechanical anti-drift verifier for BloodSpark's public PyTorch coverage ledger.

Checks 3 invariants in < 1s with zero external dependencies:
  [1/3] 100% Public API Sync: every `pub fn` in lib.blood is documented in
        docs/COVERAGE.md, and every BloodSpark symbol cited in docs/COVERAGE.md
        exists in lib.blood or src/**/*.blood.
  [2/3] Dashboard & Status Integrity: all 10 subsystem tables in docs/COVERAGE.md
        use exact statuses {SHIPPED, PARTIAL, NEEDED-V0.2, DEFERRED} and match
        the Top Summary Dashboard counts with 0 mismatches.
  [3/3] Test & Parity Proof Sync: every root symbol in SHIPPED/PARTIAL rows
        is registered in tests/invariants/manifest.blood, and every row claiming
        `Live PT fwd` / `Live PT fwd+bwd` maps to real ops in
        scripts/parity/diff_pytorch.py (ALL_OPS / BWD_BASE_OPS).

Usage:
    python3 scripts/check_coverage.py
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COVERAGE_MD = ROOT / "docs" / "COVERAGE.md"
LIB_BLOOD = ROOT / "lib.blood"
PACKAGE_BLOOD = ROOT / "package.blood"
API_GOLDEN = ROOT / "tests" / "invariants" / "api.golden"
MANIFEST_BLOOD = ROOT / "tests" / "invariants" / "manifest.blood"
DIFF_PYTORCH = ROOT / "scripts" / "parity" / "diff_pytorch.py"

VALID_STATUSES = {"SHIPPED", "PARTIAL", "NEEDED-V0.2", "DEFERRED"}
NON_FN_PREFIXES = ("src/", "lib.blood", "tests/", "scripts/", "examples/", "formal/", "docs/")


def collect_blood_symbols() -> tuple[set[str], set[str]]:
    """Return (root_pub_fns, all_symbols_in_lib_and_src)."""
    pub_fn_re = re.compile(r"^\s*pub\s+fn\s+([A-Za-z_][A-Za-z0-9_]*)\b", re.M)
    any_def_re = re.compile(
        r"^\s*(?:pub\s+|priv\s+)?(?:fn|struct|enum|type|const)\s+([A-Za-z_][A-Za-z0-9_]*)\b",
        re.M,
    )

    lib_text = LIB_BLOOD.read_text(encoding="utf-8")
    root_pub_fns = set(pub_fn_re.findall(lib_text))
    all_symbols = set(any_def_re.findall(lib_text))

    for p in (ROOT / "src").rglob("*.blood"):
        txt = p.read_text(encoding="utf-8")
        all_symbols.update(any_def_re.findall(txt))

    return root_pub_fns, all_symbols


def collect_manifest_symbols() -> set[str]:
    """Extract all root API names registered in tests/invariants/manifest.blood."""
    txt = MANIFEST_BLOOD.read_text(encoding="utf-8")
    return set(re.findall(r'name:\s*"([A-Za-z_][A-Za-z0-9_]*)"', txt))


def collect_diff_pytorch_ops() -> tuple[set[str], set[str]]:
    """Parse ALL_OPS and BWD_BASE_OPS from scripts/parity/diff_pytorch.py via AST."""
    tree = ast.parse(DIFF_PYTORCH.read_text(encoding="utf-8"))
    ops: set[str] = set()
    bwd_base: set[str] = set()
    for node in tree.body:
        target_name = None
        value = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            value = node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            value = node.value
        if target_name in ("ALL_OPS", "OPS", "BWD_BASE_OPS") and value is not None:
            items: set[str] = set()
            for sub in ast.walk(value):
                if isinstance(sub, (ast.Tuple, ast.List)):
                    for elt in sub.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            items.add(elt.value)
            if target_name in ("ALL_OPS", "OPS"):
                ops = items
            else:
                bwd_base = items
    return ops, bwd_base


def parse_coverage_md(text: str):
    """Parse Top Summary Dashboard (including Total row) and all Subsystem tables."""
    dashboard: dict[int, tuple[str, dict[str, int], int]] = {}
    dashboard_total: tuple[dict[str, int], int] | None = None
    subsystems: dict[int, list[dict[str, str]]] = {}

    in_dashboard = False
    current_sub: int | None = None

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("## Top Summary Dashboard"):
            in_dashboard = True
            current_sub = None
            continue
        m_sub = re.match(r"^##\s+Subsystem\s+(\d+):", line)
        if m_sub:
            in_dashboard = False
            current_sub = int(m_sub.group(1))
            subsystems[current_sub] = []
            continue
        if line.startswith("## ") and not line.startswith("## Subsystem"):
            in_dashboard = False
            current_sub = None
            continue

        if in_dashboard and line.startswith("|"):
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) >= 7 and cols[0].isdigit():
                idx = int(cols[0])
                counts = {
                    "SHIPPED": int(cols[2]),
                    "PARTIAL": int(cols[3]),
                    "NEEDED-V0.2": int(cols[4]),
                    "DEFERRED": int(cols[5]),
                }
                dashboard[idx] = (cols[1], counts, int(cols[6]))
            elif len(cols) >= 7 and cols[1].strip("*") == "Total":
                t_counts = {
                    "SHIPPED": int(cols[2].strip("*")),
                    "PARTIAL": int(cols[3].strip("*")),
                    "NEEDED-V0.2": int(cols[4].strip("*")),
                    "DEFERRED": int(cols[5].strip("*")),
                }
                dashboard_total = (t_counts, int(cols[6].strip("*")))

        elif current_sub is not None and line.startswith("|"):
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) >= 5 and cols[0] != "PyTorch Surface" and not cols[0].startswith(":---"):
                status = cols[1].strip("`")
                subsystems[current_sub].append(
                    {
                        "surface": cols[0],
                        "status": status,
                        "api": cols[2],
                        "parity": cols[3],
                        "missing": cols[4],
                    }
                )

    return dashboard, dashboard_total, subsystems


def extract_backtick_tokens(cell: str) -> list[str]:
    """Extract backticked BloodSpark identifiers from the API/Module cell."""
    tokens = re.findall(r"`([^`]+)`", cell)
    result: list[str] = []
    for tok in tokens:
        tok = tok.strip()
        if not tok or tok.startswith(NON_FN_PREFIXES) or tok.endswith(".blood"):
            continue
        if any(ch in tok for ch in (" ", "/", "*", "->", "(", ")", "{", "}", ".", ":", ",")):
            continue
        if re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", tok):
            result.append(tok)
    return result


def check_all() -> int:
    errors: list[str] = []

    root_pub_fns, all_symbols = collect_blood_symbols()
    manifest_syms = collect_manifest_symbols()
    diff_ops, diff_bwd_ops = collect_diff_pytorch_ops()
    cov_text = COVERAGE_MD.read_text(encoding="utf-8")
    dashboard, dashboard_total, subsystems = parse_coverage_md(cov_text)

    # --- [0/3] Header Audit Metadata Sync ---
    pkg_match = re.search(r'version:\s*"([^"]+)"', PACKAGE_BLOOD.read_text(encoding="utf-8"))
    if pkg_match:
        expected_ver = f"v{pkg_match.group(1)}"
        m_hdr_ver = re.search(r"Audited against:\*\*\s*BloodSpark\s+`(v[^`]+)`", cov_text)
        if not m_hdr_ver or m_hdr_ver.group(1) != expected_ver:
            got_ver = m_hdr_ver.group(1) if m_hdr_ver else "<missing>"
            errors.append(f"[header] Audited version `{got_ver}` != package.blood `{expected_ver}`")

    m_hdr_lib = re.search(r"`lib\.blood`\s*\(`(\d+)`\s*root `pub fn`s", cov_text)
    if not m_hdr_lib or int(m_hdr_lib.group(1)) != len(root_pub_fns):
        errors.append(f"[header] Audited lib.blood count ({m_hdr_lib.group(1) if m_hdr_lib else 'missing'}) != actual ({len(root_pub_fns)})")

    golden_count = sum(1 for ln in API_GOLDEN.read_text(encoding="utf-8").splitlines() if ":: pub fn " in ln)
    m_hdr_gold = re.search(r"`tests/invariants/api\.golden`\s*\(`(\d+)`\s*total `pub fn`s", cov_text)
    if not m_hdr_gold or int(m_hdr_gold.group(1)) != golden_count:
        errors.append(f"[header] Audited api.golden count ({m_hdr_gold.group(1) if m_hdr_gold else 'missing'}) != actual ({golden_count})")

    # --- [1/3] 100% Public API Sync (subsystem API cells only) ---
    cited_api_syms: set[str] = set()
    cited_shipped_or_partial_root_syms: set[str] = set()
    unknown_cited: list[tuple[str, str]] = []

    for sub_id, rows in sorted(subsystems.items()):
        for row in rows:
            if row["status"] in ("SHIPPED", "PARTIAL"):
                for tok in extract_backtick_tokens(row["api"]):
                    cited_api_syms.add(tok)
                    if tok not in all_symbols:
                        unknown_cited.append((row["surface"], tok))
                    if tok in root_pub_fns:
                        cited_shipped_or_partial_root_syms.add(tok)

    missing_from_cov = sorted(root_pub_fns - cited_api_syms)

    if missing_from_cov:
        errors.append(
            f"[1/3] {len(missing_from_cov)} lib.blood pub fn(s) missing from docs/COVERAGE.md: "
            + ", ".join(missing_from_cov[:15])
        )
    if unknown_cited:
        errors.append(
            f"[1/3] {len(unknown_cited)} symbol(s) cited in docs/COVERAGE.md not found in lib.blood/src/: "
            + ", ".join(f"{tok} ({surf})" for surf, tok in unknown_cited[:10])
        )

    # --- [2/3] Dashboard & Status Integrity ---
    invalid_statuses: list[tuple[int, str, str]] = []
    dashboard_mismatches: list[str] = []
    totals = {k: 0 for k in VALID_STATUSES}

    for sub_id, rows in sorted(subsystems.items()):
        counts = {k: 0 for k in VALID_STATUSES}
        for row in rows:
            st = row["status"]
            if st not in VALID_STATUSES:
                invalid_statuses.append((sub_id, row["surface"], st))
            else:
                counts[st] += 1
                totals[st] += 1
        if sub_id not in dashboard:
            dashboard_mismatches.append(f"Subsystem {sub_id} missing from Top Summary Dashboard")
        else:
            name, dash_counts, dash_total = dashboard[sub_id]
            if dash_counts != counts or dash_total != len(rows):
                dashboard_mismatches.append(
                    f"Subsystem {sub_id} ({name}): dashboard={dash_counts} (total={dash_total}) "
                    f"!= actual={counts} (total={len(rows)})"
                )

    extra_dash = sorted(set(dashboard.keys()) - set(subsystems.keys()))
    if extra_dash:
        dashboard_mismatches.append(f"Dashboard lists missing subsystem(s): {extra_dash}")
    if dashboard_total is None:
        dashboard_mismatches.append("Top Summary Dashboard is missing the aggregate Total row")
    else:
        dt_counts, dt_total = dashboard_total
        if dt_counts != totals or dt_total != sum(totals.values()):
            dashboard_mismatches.append(
                f"Dashboard Total row={dt_counts} (total={dt_total}) != actual={totals} (total={sum(totals.values())})"
            )

    if invalid_statuses:
        errors.append(f"[2/3] Invalid statuses in docs/COVERAGE.md: {invalid_statuses[:10]}")
    if dashboard_mismatches:
        errors.append("[2/3] Dashboard mismatches:\n  - " + "\n  - ".join(dashboard_mismatches))

    # --- [3/3] Test & Parity Proof Sync ---
    unregistered_manifest = sorted(cited_shipped_or_partial_root_syms - manifest_syms)
    if unregistered_manifest:
        errors.append(
            f"[3/3] {len(unregistered_manifest)} root symbol(s) in docs/COVERAGE.md missing from manifest.blood: "
            + ", ".join(unregistered_manifest)
        )

    parity_mismatches: list[str] = []
    for sub_id, rows in sorted(subsystems.items()):
        for row in rows:
            parity = row["parity"]
            if "Live PT" not in parity:
                continue
            tokens = extract_backtick_tokens(row["api"])
            norm_tokens = [re.sub(r"_(?:f32|f64)$", "", t) for t in tokens]
            if "Live PT bwd" in parity and "fwd" not in parity:
                if "tape_backward" in tokens or "tape_backward_into" in tokens:
                    if not diff_bwd_ops:
                        parity_mismatches.append(
                            f"Row '{row['surface']}' claims '{parity}' but diff_pytorch.py BWD_BASE_OPS is empty"
                        )
                    continue
                matched_bwd = [t for t in norm_tokens if t in diff_bwd_ops]
                if not matched_bwd:
                    parity_mismatches.append(
                        f"Row '{row['surface']}' claims '{parity}' but none of {tokens} is in diff_pytorch.py BWD_BASE_OPS"
                    )
                continue
            matched_fwd = [t for t in norm_tokens if t in diff_ops]
            if not matched_fwd:
                parity_mismatches.append(
                    f"Row '{row['surface']}' claims '{parity}' but none of {tokens} is in diff_pytorch.py ALL_OPS"
                )
            if "fwd+bwd" in parity:
                matched_bwd = [t for t in norm_tokens if t in diff_bwd_ops]
                if not matched_bwd:
                    parity_mismatches.append(
                        f"Row '{row['surface']}' claims '{parity}' but none of {tokens} is in diff_pytorch.py BWD_BASE_OPS"
                    )

    if parity_mismatches:
        errors.append("[3/3] Parity proof mismatches:\n  - " + "\n  - ".join(parity_mismatches))

    total_rows = sum(totals.values())
    print("=== BloodSpark PyTorch Coverage Anti-Drift Gate ===")
    print(f"[1/3] Public API Sync      : {len(root_pub_fns)} lib.blood pub fns | {len(cited_api_syms)} cited symbols checked")
    print(
        f"[2/3] Dashboard Integrity  : {total_rows} rows "
        f"(SHIPPED={totals['SHIPPED']}, PARTIAL={totals['PARTIAL']}, "
        f"NEEDED-V0.2={totals['NEEDED-V0.2']}, DEFERRED={totals['DEFERRED']})"
    )
    print(
        f"[3/3] Test & Parity Sync   : {len(cited_shipped_or_partial_root_syms)} manifest-verified root fns | "
        f"{len(diff_ops)} fwd & {len(diff_bwd_ops)} bwd diff_pytorch ops"
    )

    if errors:
        print("\nFAIL:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("\nPASS: 3/3 coverage anti-drift checks green.")
    return 0


if __name__ == "__main__":
    sys.exit(check_all())
