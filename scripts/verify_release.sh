#!/usr/bin/env bash
# Deterministic release & Blood-toolchain verification gate for BloodSpark.
#
# Runs the same checks locally, in CI, and during Blood compiler upgrades.
# Ordered fail-fast: instant static checks first, heavy release builds last.
#   [1/7] public API golden snapshot, API reference docs & PyTorch coverage sync
#   [2/7] version & toolchain sync (package.blood == lib.blood, pinned Blood toolchain)
#   [3/7] public repo hygiene & private-leak guard
#   [4/7] blood pkg fetch && blood check && blood lint (0 findings)
#   [5/7] blood test --release (full unit, parity, gradcheck, and integration suite)
#   [6/7] runnable example smoke (bloodspark_examples.regression.main --release)
#   [7/7] external consumer smoke test (fresh temp Blood package depending on bloodspark)
#
# Optional flags:
#   --fast          Stop after [4/7] and run debug `blood test` (quick preflight; skips release builds)
#   --with-bench    Also run parity-gated MLP training step micro-benchmark
#   --skip-hygiene  Skip check [3/7] (for pre-untrack local runs only)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BLOOD="${BLOOD_BIN:-$HOME/.blood/bin/blood}"
if [ ! -x "$BLOOD" ]; then
  BLOOD="$(command -v blood)"
fi

WITH_BENCH=0
SKIP_HYGIENE=0
FAST=0
for arg in "$@"; do
  case "$arg" in
    --with-bench) WITH_BENCH=1 ;;
    --skip-hygiene) SKIP_HYGIENE=1 ;;
    --fast) FAST=1 ;;
    -h|--help)
      awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
      exit 0
      ;;
    *)
      echo "Unknown flag: $arg" >&2
      exit 2
      ;;
  esac
done

cd "$ROOT"

echo "=== BloodSpark Deterministic Release Gate ==="
echo "Toolchain: $("$BLOOD" -V 2>&1 || true)"
echo "Root     : $ROOT"
echo ""

echo "[1/7] Public API golden snapshot, API reference docs & PyTorch coverage sync ..."
python3 "$ROOT/scripts/check_api_golden.py"
python3 "$ROOT/scripts/gen_api_docs.py"
python3 "$ROOT/scripts/check_coverage.py"

echo ""
echo "[2/7] Version & toolchain sync ..."
python3 "$ROOT/scripts/check_version_sync.py"
python3 "$ROOT/scripts/check_toolchain_sync.py"

echo ""
if [ "$SKIP_HYGIENE" -eq 1 ]; then
  echo "[3/7] Public hygiene check skipped (--skip-hygiene)"
else
  echo "[3/7] Public repo hygiene & private-leak guard ..."
  BAD=0
  for f in .omp/AGENTS.md blueprints BLUEPRINT.md BLUEPRINT.html GOVERNANCE_BLUEPRINT.md GOVERNANCE_BLUEPRINT.html LEARNING_BLUEPRINT.md LEARNING_BLUEPRINT.html SCRATCHPAD.md; do
    if git ls-files --error-unmatch "$f" >/dev/null 2>&1; then
      echo "ERROR: local-only file is still tracked in git: $f" >&2
      BAD=1
    fi
  done
  PRIVATE_PATH_RE='/(home|Users)/[a-zA-Z0-9_][a-zA-Z0-9._-]*/'
  if git grep -En "$PRIVATE_PATH_RE" -- ':!scripts/verify_release.sh' >/dev/null 2>&1; then
    echo "ERROR: private local path found in tracked files:" >&2
    git grep -En "$PRIVATE_PATH_RE" -- ':!scripts/verify_release.sh' >&2
    BAD=1
  fi
  if [ "$BAD" -ne 0 ]; then
    exit 1
  fi
  echo "ok: zero local-only files or private paths tracked"
fi

echo ""
echo "[4/7] blood pkg fetch && blood check && blood lint ..."
"$BLOOD" pkg fetch
"$BLOOD" check
"$BLOOD" lint

if [ "$FAST" -eq 1 ]; then
  echo ""
  echo "[fast] blood test (debug, skipping --release builds) ..."
  "$BLOOD" test
  echo ""
  echo "=== FAST PREFLIGHT PASSED ==="
  exit 0
fi

echo ""
echo "[5/7] blood test --release ..."
"$BLOOD" test --release

echo ""
echo "[6/7] Runnable example smoke (bloodspark_examples.regression.main) ..."
"$BLOOD" run bloodspark_examples.regression.main --release >/dev/null
echo "ok: regression example converged & replayed bit-exact"

echo ""
echo "[7/7] External consumer smoke test (fresh package -> bloodspark .Git dep) ..."
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
HEAD_REV="$(git rev-parse HEAD)"
PKG_VER="$(python3 -c 'import pathlib, re; print(re.search(r"version:\s*\"([^\"]+)\"", pathlib.Path("package.blood").read_text()).group(1))')"

cat > "$TMP_DIR/package.blood" <<EOF
Package {
    name: "bloodspark_consumer_smoke"
    version: "0.1.0"
    deps: [
        Dep { name: "bloodspark", source: .Git { url: "file://$ROOT", rev: "$HEAD_REV" }, caps: [.Fs, .Random] }
    ]
}
EOF

cat > "$TMP_DIR/main.blood" <<'EOF'
namespace bloodspark_consumer_smoke

@budget(max_heap_allocs: 0)
priv fn one_step(
    mut pool: bloodspark.storage.StoragePool,
    mut tape: bloodspark.autograd.Tape,
    mut grads: bloodspark.autograd.GradStore,
    mut opt: bloodspark.optim.AdamW,
    layer: bloodspark.nn.Linear,
    x_t: bloodspark.tensor.Tensor,
    y_t: bloodspark.tensor.Tensor,
    mark: bloodspark.storage.StorageMark,
) -> f32 fails {
    bloodspark.storage.InvalidStorageId,
    bloodspark.storage.DtypeMismatch,
    bloodspark.layout.RankOverflow,
    bloodspark.layout.IndexOutOfBounds,
    bloodspark.layout.AxisOutOfBounds,
    bloodspark.layout.BroadcastIncompatible,
    bloodspark.layout.NonContiguousView,
    bloodspark.layout.CannotSqueezeNonUnitDim,
    bloodspark.ops.matmul.MatmulShapeMismatch,
    bloodspark.ops.reduce.EmptyReduction,
    bloodspark.autograd.NonScalarBackward,
    bloodspark.autograd.InvalidNodeId,
    bloodspark.optim.ParamGradMismatch,
} {
    bloodspark.tape_reset(mut tape)
    let x = bloodspark.tape_const(mut tape, x_t)
    let y = bloodspark.tape_const(mut tape, y_t)
    let lv = bloodspark.linear_bind(mut tape, layer)
    let pred = bloodspark.linear_forward(mut pool, mut tape, lv, x)?
    let loss = bloodspark.mse_loss(mut pool, mut tape, pred, y)?
    bloodspark.tape_backward_into(mut pool, tape, loss, mut grads)?
    let val = bloodspark.get_f32(pool, loss.tensor, [])?
    let _ = bloodspark.adamw_step_tape(mut pool, mut opt, tape, grads)?
    bloodspark.pool_reset(mut pool, mark)
    val
}

test "external consumer smoke: flat bloodspark.* API + 0-alloc step" {
    assert bloodspark.version() == "__PKG_VER__"
    let pool = bloodspark.pool_with_capacity(64, 4096, 256)
    let tape = bloodspark.tape_with_capacity(32)
    let grads = bloodspark.grad_store_with_capacity(32)
    let layer = provide { bloodspark.rng.SeededRandom(7) } {
        bloodspark.linear_init_f32(mut pool, 2, 1)?
    }
    let opt = bloodspark.adamw_new(bloodspark.adamw_default(0.05))
    bloodspark.adamw_add_linear(mut pool, mut opt, layer)?
    let x = bloodspark.from_slice_f32(mut pool, [2, 2], [1.0, 2.0, -1.0, 0.5])?
    let y = bloodspark.from_slice_f32(mut pool, [2, 1], [3.0, -0.5])?
    let mark = bloodspark.pool_mark(pool)
    let l0 = one_step(mut pool, mut tape, mut grads, mut opt, layer, x, y, mark)?
    let l1 = one_step(mut pool, mut tape, mut grads, mut opt, layer, x, y, mark)?
    assert l1 < l0
}
EOF

sed -i "s/__PKG_VER__/$PKG_VER/g" "$TMP_DIR/main.blood"

(cd "$TMP_DIR" && "$BLOOD" pkg lock && "$BLOOD" check && "$BLOOD" test)
echo "ok: external consumer fetched via .Git, compiled & passed"

echo ""
if [ "$WITH_BENCH" -eq 1 ]; then
  echo ""
  echo "[bonus] Running parity-gated MLP training step benchmark ..."
  "$ROOT/benchmarks/.venv/bin/python" "$ROOT/benchmarks/run.py" mlp_step
fi

echo ""
echo "=== ALL RELEASE CHECKS PASSED ==="
