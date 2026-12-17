#!/usr/bin/env bash

set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${ROOT_DIR}/run_dsrl_kitchen.sh"
read -r -a gpus <<< "${GPUS:-0 1 2 3}"
read -r -a seeds <<< "${SEEDS:-40 50 60}"
tasks=(3 4)  # Separate policies for ldoor and micro.
noise_scale=2.0
num_qs=10
alpha_settings=(auto_0.01)  # auto_0.01 is already in the noise/Q sweep.
SESSION="${SESSION:-dsrl-kitchen-alpha}"

run_job() {
    local gpu="$1" run_root="$2" task_id="$3" seed="$4" alpha_setting="$5"
    local init_alpha="${alpha_setting#*_}" auto_alpha=false
    if [[ "${alpha_setting}" == auto_* ]]; then
        auto_alpha=true
    fi
    local setting="scale_${noise_scale}_q_${num_qs}_alpha_${alpha_setting}"
    local job_dir="${run_root}/${setting}/task_${task_id}/seed_${seed}"
    local cmd=(
        python train.py --config-name=train_online_dsrl_kitchen_workspace
        "online_task.task_ids=${task_id}"
        "training.noise_scale=${noise_scale}"
        "noise_policy.num_qs=${num_qs}"
        "noise_policy.init_alpha=${init_alpha}"
        "noise_policy.auto_alpha=${auto_alpha}"
        "training.device=cuda:${gpu}"
        "training.seed=${seed}"
        "exp_name=dsrl-e200-${setting}-task_${task_id}"
        "hydra.run.dir=${job_dir}"
    )
    if [[ "$dry_run" == true ]]; then
        printf '%q ' "${cmd[@]}"
        printf '\n'
        return 0
    fi

    mkdir -p "${job_dir}" || return 1
    local status_file="${run_root}/status_gpu${gpu}.tsv"
    local fields
    printf -v fields 'gpu=%s\ttask_ids=%s\tseed=%s\tnoise_scale=%s\tnum_qs=%s\tinit_alpha=%s\tauto_alpha=%s' \
        "${gpu}" "${task_id}" "${seed}" "${noise_scale}" "${num_qs}" "${init_alpha}" "${auto_alpha}"
    printf '%s\tSTART\t%s\n' "$(date --iso-8601=seconds)" "${fields}" >> "${status_file}"

    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${gpu}" \
        "${cmd[@]}" 2>&1 | tee "${job_dir}/console.log"
    local train_status=$?
    local result=DONE
    if (( train_status != 0 )); then
        result="FAILED(${train_status})"
    fi
    printf '%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "${result}" "${fields}" >> "${status_file}"
    return "${train_status}"
}

run_worker() {
    local gpu="$1" worker_id="$2" run_root="$3"
    local job_idx=0 failures=0
    local task_id seed alpha_setting

    cd "${ROOT_DIR}" || return 1
    if [[ "$dry_run" == false ]]; then
        if [[ -f "$HOME/mihomo/proxy.sh" ]]; then
            source "$HOME/mihomo/proxy.sh"
            proxy 17890
        fi
        set +u
        source "$HOME/miniforge3/etc/profile.d/conda.sh" || return 1
        conda activate kitchen || return 1
        set -u
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/usr/lib/x86_64-linux-gnu:$HOME/.mujoco/mujoco210/bin"
    fi

    for task_id in "${tasks[@]}"; do
        for seed in "${seeds[@]}"; do
            for alpha_setting in "${alpha_settings[@]}"; do
                if (( job_idx % ${#gpus[@]} == worker_id )); then
                    run_job "${gpu}" "${run_root}" "${task_id}" "${seed}" "${alpha_setting}" || ((failures += 1))
                fi
                ((job_idx += 1))
            done
        done
    done

    if [[ "$dry_run" == false ]]; then
        printf 'GPU %s finished with %s failed job(s).\n' "${gpu}" "${failures}"
    fi
    return "${failures}"
}

dry_run=false
case "${1:-}" in
    --worker) run_worker "$2" "$3" "$4"; exit $? ;;
    --dry-run) dry_run=true ;;
    "") ;;
    *) echo "Usage: $0 [--dry-run]" >&2; exit 2 ;;
esac

RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/data/outputs_remote/dsrl_kitchen_alpha_$(date +%Y%m%d_%H%M%S)}"
if [[ "$dry_run" == false ]]; then
    if ! command -v tmux >/dev/null 2>&1; then
        echo "tmux is required."
        exit 1
    fi
    if tmux has-session -t "${SESSION}" 2>/dev/null; then
        echo "tmux session already exists: ${SESSION}"
        exit 1
    fi
    mkdir -p "${RUN_ROOT}" || exit 1
fi

for worker_id in "${!gpus[@]}"; do
    gpu="${gpus[$worker_id]}"
    if [[ "$dry_run" == true ]]; then
        run_worker "${gpu}" "${worker_id}" "${RUN_ROOT}" || exit 1
        continue
    fi
    printf -v worker_cmd 'GPUS=%q SEEDS=%q bash %q --worker %q %q %q; exec zsh' \
        "${gpus[*]}" "${seeds[*]}" "${SCRIPT_PATH}" "${gpu}" "${worker_id}" "${RUN_ROOT}"
    if (( worker_id == 0 )); then
        tmux new-session -d -s "${SESSION}" -n "gpu${gpu}" "${worker_cmd}" || exit 1
    else
        tmux new-window -d -t "${SESSION}" -n "gpu${gpu}" "${worker_cmd}" || exit 1
    fi
done

if [[ "$dry_run" == false ]]; then
    job_count=$(( ${#tasks[@]} * ${#seeds[@]} * ${#alpha_settings[@]} ))
    printf 'Started %s jobs in tmux session %s.\n' "${job_count}" "${SESSION}"
    printf 'Run root: %s\n' "${RUN_ROOT}"
    printf 'Attach: tmux attach -t %s\n' "${SESSION}"
fi
