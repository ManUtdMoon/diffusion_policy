#!/usr/bin/env bash

set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${ROOT_DIR}/run_resrl_kitchen.sh"
GPUS=(0 1 2 3)
SEEDS=(40 50 60)
RES_SCALES=(0.075)
CRITIC_ACTION_INPUTS=(exec)
# Default to joint C. Set REPRESENTATION_MODE=td for B or off for A.
# C follows ScaleMRL by default. ENCODER_FREQ=250 groups prediction updates by Q step.
# 0 knob1, 1 light, 2 sdoor, 3 ldoor, 4 micro.
session_suffix=
if [[ "${1:-}" == --pairs ]]; then
    shift
    session_suffix=-pairs
    TASK_IDS='[3,4] [0,3] [0,1] [0,2] [0,4] [1,2] [1,3] [1,4] [2,3] [2,4]'
else
    TASK_IDS="${TASK_IDS:-null}"
fi
if [[ "${TASK_IDS}" == null || "${TASK_IDS}" == '[0,1,2,3,4]' ]]; then
    TASK_IDS=null
    REPRESENTATION_MODE="${REPRESENTATION_MODE:-predict}"
else
    REPRESENTATION_MODE="${REPRESENTATION_MODE:-off}"
fi
case "${REPRESENTATION_MODE}" in
    off) variant=fixed ;;
    td|predict) variant="${REPRESENTATION_MODE}" ;;
    *) echo "Expected REPRESENTATION_MODE=off, td or predict" >&2; exit 2 ;;
esac
if [[ "${REPRESENTATION_MODE}" == predict && -n "${ENCODER_FREQ:-}" ]]; then
    variant+="-enc${ENCODER_FREQ}"
fi
SESSION="${SESSION:-resrl-kitchen-${variant}${session_suffix}}"
read -r -a tasks <<< "${TASK_IDS}"

run_job() {
    local gpu="$1" run_root="$2" task_ids="$3" seed="$4" res_scale="$5" critic_action_input="$6"
    local setting="scale_${res_scale}_${critic_action_input}"
    local task_tag="task_${task_ids}"
    local -a overrides=()
    if [[ "${task_ids}" =~ ^\[([0-4,]+)\]$ ]]; then
        task_tag="task_${BASH_REMATCH[1]//,/_}"
    elif [[ "${task_ids}" == null ]]; then
        task_tag=task_all
    fi
    # Cap training at 5 workers per task and 1M total replay slots for larger groups.
    # Evaluation keeps its own 25 workers.
    if [[ "${task_ids}" == null || "${task_ids}" == *,*,* ]]; then
        overrides+=(training.n_envs_per_task=5 training.buffer_size=1000000)
    fi
    if [[ "${REPRESENTATION_MODE}" == predict && -n "${ENCODER_FREQ:-}" ]]; then
        overrides+=("training.encoder_freq=${ENCODER_FREQ}")
    fi
    local job_dir="${run_root}/${setting}/${task_tag}/seed_${seed}"
    local cmd=(
        python train.py --config-name=train_online_resrl_kitchen_workspace
        "online_task.task_ids=${task_ids}"
        "res_policy.representation.mode=${REPRESENTATION_MODE}"
        "${overrides[@]}"
        "training.res_scale=${res_scale}"
        "res_policy.critic_action_input=${critic_action_input}"
        "training.device=cuda:${gpu}"
        "training.seed=${seed}"
        "exp_name=resrl-e200-${variant}-${setting}-${task_tag}-utd1"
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
    printf -v fields 'gpu=%s\tres_scale=%s\tcritic_action_input=%s\ttask_ids=%s\tseed=%s' \
        "${gpu}" "${res_scale}" "${critic_action_input}" "${task_ids}" "${seed}"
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
    local task_ids seed res_scale critic_action_input

    cd "${ROOT_DIR}" || return 1
    if [[ "$dry_run" == false ]]; then
        source "$HOME/mihomo/proxy.sh"
        proxy 17890
        set +u
        source "$HOME/miniforge3/etc/profile.d/conda.sh" || return 1
        conda activate kitchen || return 1
        set -u
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/usr/lib/x86_64-linux-gnu:$HOME/.mujoco/mujoco210/bin"
    fi

    # Round-robin over jobs, regardless of how many parameter settings are active.
    for task_ids in "${tasks[@]}"; do
        for seed in "${SEEDS[@]}"; do
            for res_scale in "${RES_SCALES[@]}"; do
                for critic_action_input in "${CRITIC_ACTION_INPUTS[@]}"; do
                    if (( job_idx % ${#GPUS[@]} == worker_id )); then
                        run_job "${gpu}" "${run_root}" "${task_ids}" "${seed}" \
                            "${res_scale}" "${critic_action_input}" || ((failures += 1))
                    fi
                    ((job_idx += 1))
                done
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
    *) echo "Usage: $0 [--pairs] [--dry-run]" >&2; exit 2 ;;
esac

RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/data/outputs_remote/resrl_kitchen_${variant}_$(date +%Y%m%d_%H%M%S)}"
job_count=$(( ${#tasks[@]} * ${#SEEDS[@]} * ${#RES_SCALES[@]} * ${#CRITIC_ACTION_INPUTS[@]} ))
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

for worker_id in "${!GPUS[@]}"; do
    (( worker_id < job_count )) || break
    gpu="${GPUS[$worker_id]}"
    if [[ "$dry_run" == true ]]; then
        run_worker "${gpu}" "${worker_id}" "${RUN_ROOT}" || exit 1
        continue
    fi
    printf -v worker_cmd 'TASK_IDS=%q REPRESENTATION_MODE=%q ENCODER_FREQ=%q bash %q --worker %q %q %q; exec zsh' \
        "${TASK_IDS}" "${REPRESENTATION_MODE}" "${ENCODER_FREQ:-}" "${SCRIPT_PATH}" "${gpu}" "${worker_id}" "${RUN_ROOT}"
    if (( worker_id == 0 )); then
        tmux new-session -d -s "${SESSION}" -n "gpu${gpu}" "${worker_cmd}" || exit 1
    else
        tmux new-window -d -t "${SESSION}" -n "gpu${gpu}" "${worker_cmd}" || exit 1
    fi
done

if [[ "$dry_run" == false ]]; then
    printf 'Started %s jobs in tmux session %s.\n' "${job_count}" "${SESSION}"
    printf 'Run root: %s\n' "${RUN_ROOT}"
    printf 'Attach: tmux attach -t %s\n' "${SESSION}"
fi
