#!/usr/bin/env bash
# Usage: HOT=95 nohup setsid bash scripts/thermal_guard.sh logs/thermal_<date>.log &
# Settings via environment: HOT (default 88), COOL (80), N_HOT readings (2), MIN_PAUSE seconds (300).
# Thermal guard for the overnight runs: log temperatures every 30 s; if the CPU (Tctl)
# stays >= HOT for 3 readings, SIGSTOP the newest half of the heavy processes (TALYS,
# training workers); SIGCONT them all once it is <= COOL. Pausing changes no results.
LOG=${1:?log file}; HOT=${HOT:-88}; COOL=${COOL:-80}; N_HOT=${N_HOT:-2}; MIN_PAUSE=${MIN_PAUSE:-300}; paused_at=0
hot_count=0; paused=""
# never leave anything paused: resume on any exit of the guard
trap '[ -n "$paused" ] && kill -CONT $paused 2>/dev/null; echo "$(date +%T) guard exiting, resumed [$paused]" >> "$LOG"' EXIT
trap 'exit 0' TERM INT HUP
# only real executables: TALYS, and python processes running nnxs or its spawned workers
# (never shells, whose command text may contain these words)
heavy() { ps -eo pid=,comm=,args= | awk '($2=="talys") || ($2 ~ /^(python|python3|nnxs)/ && ($0 ~ /multiprocessing[.]spawn/ || $0 ~ /nnxs/)) {print $1}' | sort -n; }
while true; do
  cpu=$(sensors k10temp-pci-00c3 2>/dev/null | awk '/Tctl/ {gsub(/[+°C]/,"",$2); print int($2)}')
  gpu=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader 2>/dev/null | head -1)
  nvme=$(sensors nvme-pci-0400 2>/dev/null | awk '/Composite/ {gsub(/[+°C]/,"",$2); print int($2)}')
  load=$(cut -d' ' -f1 /proc/loadavg); n=$(heavy | wc -l)
  echo "$(date +%T) cpu=${cpu}C gpu=${gpu}C nvme=${nvme}C load=$load heavy=$n paused=[${paused}]" >> "$LOG"
  if [ -n "$cpu" ] && [ "$cpu" -ge "$HOT" ]; then hot_count=$((hot_count+1)); else hot_count=0; fi
  if [ "$hot_count" -ge "$N_HOT" ] && [ -z "$paused" ]; then
    pids=$(heavy | tail -n $(( (n+1)/2 )) | tr '\n' ' ')
    if [ -n "$pids" ]; then kill -STOP $pids 2>/dev/null; paused="$pids"; echo "$(date +%T) THROTTLE: cpu ${cpu}C >= ${HOT}C, paused $pids" >> "$LOG"; paused_at=$(date +%s); ps -o pid=,comm=,args= -p "$(echo $pids | tr " " ",")" | cut -c1-160 >> "$LOG"; fi
  fi
  if [ -n "$paused" ] && [ -n "$cpu" ] && [ "$cpu" -le "$COOL" ] && [ $(( $(date +%s) - paused_at )) -ge "$MIN_PAUSE" ]; then
    kill -CONT $paused 2>/dev/null; echo "$(date +%T) RESUME: cpu ${cpu}C <= ${COOL}C, resumed $paused" >> "$LOG"; paused=""
  fi
  sleep 30
done
