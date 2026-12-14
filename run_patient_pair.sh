#!/usr/bin/env bash
# Canonical Phase-1 phenotype runner: matched acquisition, abrupt/linear extinction,
# then matched continuation probes. The two condition pipelines run concurrently.
set -euo pipefail

if (( $# < 1 )); then
  echo "Usage: $0 OUTPUT_ROOT [TRAIN_SEED=24] [BRANCH_SEED=TRAIN_SEED] [--no-plots] [--torch-threads N] [TRAIN_ARGS...]" >&2
  exit 2
fi

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
patient_python="${PATIENT_PYTHON:-python}"
output_root="$1"
train_seed="${2:-24}"
branch_seed="${3:-$train_seed}"
extra_train_args=()
common_args=()
branch_args=()
branch_only_source=""
remaining_args=("${@:4}")
for ((i = 0; i < ${#remaining_args[@]}; i++)); do
  arg="${remaining_args[$i]}"
  case "$arg" in
    --no-plots|--torch-threads=*)
      common_args+=("$arg")
      ;;
    --torch-threads)
      if ((i + 1 >= ${#remaining_args[@]})); then
        echo "--torch-threads requires a value" >&2
        exit 2
      fi
      common_args+=("$arg" "${remaining_args[$((i + 1))]}")
      ((i += 1))
      ;;
    --branch-only-source)
      if ((i + 1 >= ${#remaining_args[@]})); then
        echo "--branch-only-source requires a value" >&2
        exit 2
      fi
      branch_only_source="${remaining_args[$((i + 1))]}"
      ((i += 1))
      ;;
    --branch-set)
      if ((i + 1 >= ${#remaining_args[@]})); then
        echo "--branch-set requires FIELD=VALUE" >&2
        exit 2
      fi
      branch_args+=("--set" "${remaining_args[$((i + 1))]}")
      ((i += 1))
      ;;
    *)
      extra_train_args+=("$arg")
      ;;
  esac
done

cd "$repo_root"

"$patient_python" -m data.paper_cache

abrupt_dir="$output_root/seed${train_seed}_abrupt"
linear_dir="$output_root/seed${train_seed}_linear"

run_condition() {
  local schedule="$1"
  local run_dir="$2"
  local source_run_dir
  local status

  if [[ -n "$branch_only_source" ]]; then
    source_run_dir="$branch_only_source/seed${train_seed}_${schedule}"
    echo "[pair][$schedule] branch-only $source_run_dir -> $run_dir/branch"
    "$patient_python" -m model.patient.branch "$source_run_dir" \
      --seed "$branch_seed" --output-root "$run_dir/branch" \
      "${common_args[@]}" "${branch_args[@]}" || {
        status=$?
        echo "[pair][$schedule] branch-only continuations failed (exit $status)" >&2
        return "$status"
      }
    echo "[pair][$schedule] branch-only complete"
    return 0
  fi

  echo "[pair][$schedule] training -> $run_dir"
  "$patient_python" -m model.patient.train "$run_dir" \
    --seed "$train_seed" --extinction-schedule "$schedule" \
    --acquisition-steps 150 --p-shock-acq 1 \
    --reacq-steps 50 --p-shock-reacq 1 --reacq-delay-steps 1000 \
    "${common_args[@]}" \
    "${extra_train_args[@]}" || {
      status=$?
      echo "[pair][$schedule] training failed (exit $status)" >&2
      return "$status"
    }

  echo "[pair][$schedule] running continuations"
  "$patient_python" -m model.patient.branch "$run_dir" \
    --seed "$branch_seed" "${common_args[@]}" || {
      status=$?
      echo "[pair][$schedule] continuations failed (exit $status)" >&2
      return "$status"
    }

  echo "[pair][$schedule] complete"
}

run_condition abrupt "$abrupt_dir" &
abrupt_pid=$!
run_condition linear "$linear_dir" &
linear_pid=$!

# Wait for both pipelines even if one fails, so a successful condition is not discarded midway.
abrupt_status=0
linear_status=0
wait "$abrupt_pid" || abrupt_status=$?
wait "$linear_pid" || linear_status=$?

if (( abrupt_status != 0 || linear_status != 0 )); then
  echo "[pair] failed: abrupt=$abrupt_status linear=$linear_status" >&2
  if (( abrupt_status != 0 )); then
    exit "$abrupt_status"
  fi
  exit "$linear_status"
fi

echo "[pair] complete: abrupt and linear"
