#!/bin/bash

# Stack Demo Dedicated Test Script
# Dedicated test for BPF Stack Map LIFO (Last In, First Out) functionality

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/run_common.sh"

run_single_demo_main \
    "Stack" "uprobe_stack" "LIFO" "Last In, First Out" \
    "reverse chronological order" "Latest events are popped first" \
    "run_queue_demo.sh" "Queue" "${1:-}"
