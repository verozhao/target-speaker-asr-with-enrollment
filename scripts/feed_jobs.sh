#!/bin/bash
# Feed a list of tasks to short Slurm jobs, for partitions that accept only one job per
# user at a time (e.g. an interactive queue). Run it on a login node:
#   PARTS="part-a part-b" JOBFILE=slurm/job.sbatch TSASR_SKIP_EXISTING=1 \
#     nohup bash scripts/feed_jobs.sh scripts/final_tasks.txt > logs/feed.log 2>&1 &
# Each partition gets at most one job of ours. A task is repeated until one of its jobs
# ends COMPLETED: evaluations skip finished tests (TSASR_SKIP_EXISTING=1) and training
# continues from <out-dir>/last. A task that FAILS twice is given up, with everything
# that waits for it. Task file lines: name|after1,after2|command  (# starts a comment)
# Restarting the script is safe: its progress lives in STATE.
TASKS=${1:?usage: feed_jobs.sh TASK_FILE}
STATE=${STATE:-logs/feed_state}
PARTS=${PARTS:?set PARTS to the partition names}
JOBFILE=${JOBFILE:-slurm/job.sbatch}
TIME=${TIME:-01:00:00}
SLEEP=${SLEEP:-60}
mkdir -p "$STATE"
log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
while true; do
  # 1. collect results of our jobs that have left the queue
  for f in "$STATE"/*.job; do
    [ -e "$f" ] || continue
    name=$(basename "$f" .job); id=$(cat "$f")
    [ -n "$(squeue -h -j "$id" -o %i 2>/dev/null)" ] && continue
    st=$(sacct -n -X -j "$id" -o State 2>/dev/null | head -1 | tr -d ' ')
    case "$st" in
      COMPLETED) touch "$STATE/$name.done"; rm -f "$f"; log "$name done ($id)" ;;
      TIMEOUT|PREEMPTED|NODE_FAIL|CANCELLED*) rm -f "$f"; log "$name piece $id ended $st, will continue" ;;
      FAILED|OUT_OF_MEMORY)
        n=$(( $(cat "$STATE/$name.fails" 2>/dev/null || echo 0) + 1 )); echo $n > "$STATE/$name.fails"; rm -f "$f"
        if [ "$n" -ge 2 ]; then touch "$STATE/$name.failed"; log "$name FAILED twice, giving up (see logs/$name-$id.out)"
        else log "$name piece $id $st, trying once more"; fi ;;
      *) ;;  # accounting not updated yet
    esac
  done
  # 2. fill each free partition with the first task that is ready
  left=0
  for p in $PARTS; do
    [ -n "$(squeue -h -u "$USER" -p "$p" -o %i 2>/dev/null)" ] && { left=1; continue; }
    while IFS='|' read -r name after cmd; do
      case "$name" in ""|\#*) continue ;; esac
      [ -e "$STATE/$name.done" ] || [ -e "$STATE/$name.failed" ] && continue
      left=1
      [ -e "$STATE/$name.job" ] && continue
      ready=1
      for a in ${after//,/ }; do
        [ -e "$STATE/$a.failed" ] && { touch "$STATE/$name.failed"; log "$name skipped, $a failed"; ready=0; break; }
        [ -e "$STATE/$a.done" ] || ready=0
      done
      [ "$ready" = 1 ] || continue
      id=$(sbatch --parsable --partition="$p" --time="$TIME" --job-name="$name" \
           --output="logs/%x-%j.out" "$JOBFILE" bash -c "$cmd" 2>>"$STATE/sbatch.err")
      if [ -n "$id" ]; then echo "$id" > "$STATE/$name.job"; log "$name piece $id on $p"; else log "sbatch refused $name on $p (see $STATE/sbatch.err)"; fi
      break
    done < "$TASKS"
  done
  pending=$(ls "$STATE"/*.job 2>/dev/null | wc -l | tr -d " ")
  if [ "$left" = 0 ] && [ "$pending" = 0 ]; then log "all tasks finished"; exit 0; fi
  sleep "$SLEEP"
done
