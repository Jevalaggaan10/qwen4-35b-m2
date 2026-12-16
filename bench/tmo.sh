#!/bin/bash
# usage: bench/tmo.sh SECS cmd [args...]
# Runs cmd with a hard wall-clock cap: SIGALRM after SECS kills it (alarm survives exec).
# Put it INSIDE /usr/bin/time so the alarm hits the real process, not the time wrapper:
#   /usr/bin/time -l bench/tmo.sh 1800 llama-perplexity ...
exec perl -e '$s = shift; alarm $s; exec { $ARGV[0] } @ARGV or die "exec failed: $!\n"' "$@"
