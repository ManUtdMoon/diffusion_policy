#!/usr/bin/env bash

set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${ROOT_DIR}/run_bon.sh"
# Usage: ./run_bon.sh [iql|mc]
VALUE_METHOD="${1:-iql}"
case "${VALUE_METHOD}" in
    iql|mc) ;;
    *) echo "Usage: $0 [iql|mc]" >&2; exit 2 ;;
esac
SESSION="${SESSION:-bon-kitchen-${VALUE_METHOD}}"
GPUS=(0 1 2 3)
SEEDS=(40 50 60)
# 0 knob1, 1 light, 2 sdoor, 3 ldoor, 4 micro. Use TASK_IDS=null for a joint run.
TASK_IDS="${TASK_IDS:-0 1 2 3 4}"
read -r -a tasks <<< "${TASK_IDS}"

run_worker() {
    source "$HOME/mihomo/proxy.sh"
    proxy 17890

    local gpu="$1"
    local worker_id="$2"
    local run_root="$3"
    local job_idx=0
    local failures=0

    cd "${ROOT_DIR}"
    set +u
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
    conda activate kitchen
    set -u
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/usr/lib/x86_64-linux-gnu:$HOME/.mujoco/mujoco210/bin"

    for task_ids in "${tasks[@]}"; do
        for seed in "${SEEDS[@]}"; do
            if (( job_idx % ${#GPUS[@]} != worker_id )); then
                ((job_idx += 1))
                continue
            fi

            local task_tag="task_${task_ids}"
            [[ "${task_ids}" == "null" ]] && task_tag=task_all
            local exp_name="bon-e200-${VALUE_METHOD}-${task_tag}"
            local job_dir="${run_root}/${task_tag}/seed_${seed}"
            mkdir -p "${job_dir}"
            printf '%s\tSTART\tgpu=%s\ttask_ids=%s\tseed=%s\n' \
                "$(date --iso-8601=seconds)" "${gpu}" "${task_ids}" "${seed}" >> "${run_root}/status_gpu${gpu}.tsv"

            MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${gpu}" \
                python train.py \
                --config-name=train_online_bon_kitchen_workspace \
                "policy.value_method=${VALUE_METHOD}" \
                "online_task.task_ids=${task_ids}" \
                "training.device=cuda:${gpu}" \
                "training.seed=${seed}" \
                "exp_name=${exp_name}" \
                "hydra.run.dir=${job_dir}" \
                2>&1 | tee "${job_dir}/console.log"
            local train_status=${PIPESTATUS[0]}

            if (( train_status == 0 )); then
                printf '%s\tDONE\tgpu=%s\ttask_ids=%s\tseed=%s\n' \
                    "$(date --iso-8601=seconds)" "${gpu}" "${task_ids}" "${seed}" >> "${run_root}/status_gpu${gpu}.tsv"
            else
                printf '%s\tFAILED(%s)\tgpu=%s\ttask_ids=%s\tseed=%s\n' \
                    "$(date --iso-8601=seconds)" "${train_status}" "${gpu}" "${task_ids}" "${seed}" \
                    >> "${run_root}/status_gpu${gpu}.tsv"
                ((failures += 1))
            fi
            ((job_idx += 1))
        done
    done

    printf 'GPU %s finished with %s failed job(s).\n' "${gpu}" "${failures}"
    return "${failures}"
}

if [[ "${2:-}" == "--worker" ]]; then
    run_worker "$3" "$4" "$5"
    exit $?
fi

if ! command -v tmux >/dev/null 2>&1; then
    echo "tmux is required."
    exit 1
fi
if tmux has-session -t "${SESSION}" 2>/dev/null; then
    echo "tmux session already exists: ${SESSION}"
    exit 1
fi

RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/data/outputs_remote/bon_kitchen_${VALUE_METHOD}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${RUN_ROOT}"

for worker_id in "${!GPUS[@]}"; do
    gpu="${GPUS[$worker_id]}"
    window="gpu${gpu}"
    printf -v worker_cmd 'TASK_IDS=%q bash %q %q --worker %q %q %q; exec zsh' \
        "${TASK_IDS}" "${SCRIPT_PATH}" "${VALUE_METHOD}" "${gpu}" "${worker_id}" "${RUN_ROOT}"
    if (( worker_id == 0 )); then
        tmux new-session -d -s "${SESSION}" -n "${window}" "${worker_cmd}"
    else
        tmux new-window -d -t "${SESSION}" -n "${window}" "${worker_cmd}"
    fi
done

printf 'Started %s jobs in tmux session %s.\n' "$(( ${#tasks[@]} * ${#SEEDS[@]} ))" "${SESSION}"
printf 'Run root: %s\n' "${RUN_ROOT}"
printf 'Attach: tmux attach -t %s\n' "${SESSION}"
