#!/usr/bin/env bash

set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${ROOT_DIR}/run_bon.sh"
SESSION="${SESSION:-bon-kitchen}"
GPUS=(0 1 2 3)
SEEDS=(40 50 60)
# 0 knob1, 2 sdoor, 3 ldoor, 4 micro; null runs all five tasks. light (1) is done.
TASK_IDS=(0 1 2 3 4 null)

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

    for task_ids in "${TASK_IDS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            if (( job_idx % ${#GPUS[@]} != worker_id )); then
                ((job_idx += 1))
                continue
            fi

            local task_tag="task_${task_ids}"
            [[ "${task_ids}" == "null" ]] && task_tag="task_all"
            local exp_name="bon-e200-mc-${task_tag}"
            local job_dir="${run_root}/${task_tag}/seed_${seed}"
            mkdir -p "${job_dir}"
            printf '%s\tSTART\tgpu=%s\ttask_ids=%s\tseed=%s\n' \
                "$(date --iso-8601=seconds)" "${gpu}" "${task_ids}" "${seed}" >> "${run_root}/status_gpu${gpu}.tsv"

            MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${gpu}" \
                python train.py \
                --config-name=train_online_bon_kitchen_workspace \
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

if [[ "${1:-}" == "--worker" ]]; then
    run_worker "$2" "$3" "$4"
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

RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/data/outputs_remote/bon_kitchen_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${RUN_ROOT}"

for worker_id in "${!GPUS[@]}"; do
    gpu="${GPUS[$worker_id]}"
    window="gpu${gpu}"
    worker_cmd="bash '${SCRIPT_PATH}' --worker '${gpu}' '${worker_id}' '${RUN_ROOT}'; exec zsh"
    if (( worker_id == 0 )); then
        tmux new-session -d -s "${SESSION}" -n "${window}" "${worker_cmd}"
    else
        tmux new-window -d -t "${SESSION}" -n "${window}" "${worker_cmd}"
    fi
done

printf 'Started %s jobs in tmux session %s.\n' "$(( ${#TASK_IDS[@]} * ${#SEEDS[@]} ))" "${SESSION}"
printf 'Run root: %s\n' "${RUN_ROOT}"
printf 'Attach: tmux attach -t %s\n' "${SESSION}"
