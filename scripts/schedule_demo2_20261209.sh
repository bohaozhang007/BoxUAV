#!/usr/bin/env bash
set -euo pipefail

export TZ=Asia/Shanghai
ROOT=/mnt/project_modelware/hxguan/hyk/bh/TJK/BoxUAV
SCRIPT="$ROOT/scripts/schedule_demo2_20261209.sh"
LOG_DIR="$ROOT/logs/scheduled_20261209"
TARGET='%0'
GPUS=0,1,2,3
cd "$ROOT"
mkdir -p "$LOG_DIR"

log() {
    printf '[%s] %s\n' "$(date -Is)" "$*"
}

training_command() {
    TRAIN=(.venv/bin/python -u scripts/train.py boxuav_pi05
        --exp-name "demo2_$1" --no-wandb-enabled)
    if [[ "$1" == setting1 ]]; then
        TRAIN+=(--model.no-use-depth)
    elif [[ "$1" == setting3 ]]; then
        TRAIN+=(--model.depth-only)
    elif [[ "$1" == setting4 ]]; then
        TRAIN+=(--model.depth-only --model.rgb-roi-grid-size 1)
    elif [[ "$1" != setting2 ]]; then
        return 1
    fi
}

gpu_idle() {
    local usage processes
    usage=$(nvidia-smi -i "$GPUS" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) || return 1
    processes=$(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
    [[ -z "$processes" ]] || return 1
    awk -F, '{
        gsub(/[[:space:]]/, "")
        if ($1 !~ /^[0-9]+$/ || $2 !~ /^[0-9]+$/ || $1+0 > 128 || $2+0 != 0) busy=1
    } END {exit !(NR==4 && !busy)}' <<< "$usage"
}

pane_idle() {
    local info pane_pid pane_command pane_dead pane_mode children
    info=$(tmux display-message -p -t "$TARGET" '#{pane_pid} #{pane_current_command} #{pane_dead} #{pane_in_mode}') || return 1
    read -r pane_pid pane_command pane_dead pane_mode <<< "$info"
    [[ "$pane_command" == bash && "$pane_dead" == 0 && "$pane_mode" == 0 ]] || return 1
    children=$(ps -o pid= --ppid "$pane_pid" || true)
    [[ -z "${children//[[:space:]]/}" ]]
}

if [[ "${1:-}" == run ]]; then
    training_command "$2"
    export CUDA_VISIBLE_DEVICES="$GPUS"
    export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
    export WANDB_MODE=disabled
    exec > >(tee -a "$LOG_DIR/$2.log") 2>&1
    log "Starting $2 on GPUs $GPUS"
    printf '%q ' "${TRAIN[@]}"
    printf '\n'
    set +e
    "${TRAIN[@]}"
    result=$?
    set -e
    log "$2 finished with exit code $result"
    printf '%s\n' "$result" > "$LOG_DIR/$2.exit_code"
    exit "$result"
fi

if [[ "${1:-}" == --check ]]; then
    for setting in setting2 setting1 setting3 setting4; do
        training_command "$setting"
        printf '%q ' "${TRAIN[@]}"
        printf '\n'
    done
    if gpu_idle; then log 'GPUs idle'; else log 'GPUs busy or query failed'; fi
    if pane_idle; then log 'Pane idle'; else log 'Pane busy or unavailable'; fi
    exit 0
fi

exec 9> "$LOG_DIR/scheduler.lock"
flock -n 9 || { log 'Scheduler already running'; exit 1; }
exec > >(tee -a "$LOG_DIR/scheduler.log") 2>&1
declare -A NEXT
if [[ "${1:-}" == schedule34 ]]; then
    JOBS=(setting3 setting4)
    if [[ ! -f "$LOG_DIR/schedule34.times" ]]; then
        start=$(date +%s)
        printf '%s %s\n' "$start" "$(( start + 21600 ))" > "$LOG_DIR/schedule34.times"
    fi
    read -r start delayed < "$LOG_DIR/schedule34.times"
    NEXT[setting3]=$start
    NEXT[setting4]=$delayed
else
    JOBS=(setting2 setting1)
    NEXT[setting2]=$(date -d '2026-12-09 02:00:00' +%s)
    NEXT[setting1]=$(date -d '2026-12-09 07:00:00' +%s)
fi
for setting in "${JOBS[@]}"; do
    log "Scheduled $setting at $(date -d "@${NEXT[$setting]}" -Is); GPUs $GPUS; pane $TARGET"
done

while true; do
    pending=0
    for setting in "${JOBS[@]}"; do
        [[ -f "$LOG_DIR/$setting.submitted" ]] && continue
        pending=1
        (( $(date +%s) >= NEXT[$setting] )) || continue
        if ! gpu_idle || ! pane_idle; then
            NEXT[$setting]=$(( $(date +%s) + 3600 ))
            log "$setting: GPUs or pane busy/unavailable; retry at $(date -d "@${NEXT[$setting]}" -Is)"
            continue
        fi
        if [[ -e "$ROOT/checkpoints/boxuav_pi05/demo2_$setting" ]]; then
            log "ERROR: demo2_$setting checkpoint directory already exists; stopping scheduler without overwriting"
            exit 1
        fi
        printf -v command 'bash %q run %q' "$SCRIPT" "$setting"
        # Mark before submission so restarting this scheduler cannot queue a duplicate.
        date -Is > "$LOG_DIR/$setting.submitted"
        if ! tmux send-keys -t "$TARGET" -l "$command"; then
            rm "$LOG_DIR/$setting.submitted"
            exit 1
        fi
        tmux send-keys -t "$TARGET" Enter
        log "$setting submitted to pane $TARGET"
        # Let the shell start the command before checking the next job.
        sleep 5
    done
    (( pending )) || break
    delay=60
    for setting in "${JOBS[@]}"; do
        [[ -f "$LOG_DIR/$setting.submitted" ]] && continue
        remaining=$(( NEXT[$setting] - $(date +%s) ))
        (( remaining < delay )) && delay=$remaining
    done
    (( delay > 0 )) || delay=1
    sleep "$delay"
done
log 'Both training commands submitted; training output and exit codes are logged separately.'
