#!/usr/bin/env bash
# Runs the watcher for the trading day. Called by cron every 10 minutes during
# market hours (Mon–Fri): flock ensures only one watcher runs at a time, so a
# later trigger is a no-op while one is running, and restarts it if it crashed
# or the machine was off/asleep at 09:00.
cd "$(dirname "$0")" || exit 1
mkdir -p logs
exec flock -n /tmp/pro_trader_watcher.lock \
  .venv/bin/python -u watcher.py --interval 30 --ai --stop-at 15:31 \
  >> "logs/watcher-$(date +%F).log" 2>&1
