#!/bin/bash

# Queue Demo Dedicated Test Script
# Dedicated test for BPF Queue Map FIFO (First In, First Out) functionality

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/run_common.sh"

run_single_demo_main \
    "Queue" "uprobe_queue" "FIFO" "First In, First Out" \
    "chronological order" "Earliest events are popped first" \
    "run_stack_demo.sh" "Stack" "${1:-}"
