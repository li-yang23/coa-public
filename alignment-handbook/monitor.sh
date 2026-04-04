#!/bin/bash

# 监控 logs 目录下最近 10 分钟内被修改过的最新日志
echo "Searching for the latest log file..."

while true; do
    # 找到最近修改过的那个 .log 文件
    LATEST_LOG=$(find logs/ -name "*.log" -mmin -10 -type f -printf '%T@ %p\n' | sort -n | tail -1 | cut -f2- -d" ")

    if [ -n "$LATEST_LOG" ]; then
        echo "--- Monitoring: $LATEST_LOG ---"
        # 使用 tail -f 实时追踪，直到这个文件停止增长（或者任务结束）
        # --pid 让 tail 在检测到文件不再变动或关联进程结束时有退出机制的可能
        tail -f "$LATEST_LOG"
    else
        echo "No active logs found. Waiting..."
        sleep 5
    fi
done
