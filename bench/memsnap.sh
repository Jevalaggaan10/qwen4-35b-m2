#!/bin/bash
# usage: memsnap.sh LABEL LOGFILE  — appends swap, vm_stat, memory_pressure snapshot
{ echo "=== memsnap $1 $(date '+%F %T') ==="; sysctl vm.swapusage; vm_stat; memory_pressure | tail -n 12; echo; } >> "$2"
