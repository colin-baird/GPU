#!/bin/sh
# expect_divergence.sh — the mutation gate's assertion wrapper.
#
# Runs a replay executable that has been given a deliberate perturbation and
# requires BOTH halves of the contract: a nonzero exit status AND a first-
# divergence line on stdout. Exit status alone is too weak (a crash, a missing
# trace file, or an argument typo also exits nonzero), and the DIVERGENCE line
# alone would not prove the harness fails the build.
#
# Usage: expect_divergence.sh <replay-executable> [args...]
set -u

if [ "$#" -lt 1 ]; then
    echo "expect_divergence.sh: need a command to run" >&2
    exit 2
fi

output=$("$@" 2>&1)
status=$?

echo "$output"

if [ "$status" -eq 0 ]; then
    echo "expect_divergence.sh: command exited 0; the mutation was not caught" >&2
    exit 1
fi

# Exit 2 is the harness's own "could not run" status (bad trace, bad argument),
# never a comparison result.
if [ "$status" -eq 2 ]; then
    echo "expect_divergence.sh: command failed to run (exit 2) rather than diverging" >&2
    exit 1
fi

case "$output" in
    *DIVERGENCE*) ;;
    *)
        echo "expect_divergence.sh: no DIVERGENCE line reported" >&2
        exit 1
        ;;
esac

exit 0
