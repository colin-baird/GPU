#!/bin/sh
# expect_tb_failure.sh — the L1 mutation gate's assertion wrapper.
#
# Runs one Catch2 scenario against a deliberately broken copy of a unit and
# requires BOTH halves of the contract: a nonzero exit status AND a Catch2
# assertion-failure report. Exit status alone is too weak — a crash, a missing
# test-name filter, or a Verilator abort also exits nonzero, and none of those
# is the scenario catching the defect.
#
# A filter that matches no test case is itself a failure: Catch2 exits nonzero
# for "no tests ran", which would otherwise look exactly like a caught mutation.
#
# Usage: expect_tb_failure.sh <tb-executable> <catch2-test-name> [args...]
set -u

if [ "$#" -lt 2 ]; then
    echo "expect_tb_failure.sh: need an executable and a test name" >&2
    exit 2
fi

output=$("$@" 2>&1)
status=$?

echo "$output"

case "$output" in
    *"No tests ran"*|*"No test cases matched"*|*"no test cases matched"*)
        echo "expect_tb_failure.sh: the test-name filter matched nothing" >&2
        exit 1
        ;;
esac

if [ "$status" -eq 0 ]; then
    echo "expect_tb_failure.sh: the scenario PASSED against the mutant; the" \
         "defect it exists to catch is not covered" >&2
    exit 1
fi

case "$output" in
    *FAILED:*) ;;
    *)
        echo "expect_tb_failure.sh: no Catch2 assertion failure reported;" \
             "the run died some other way" >&2
        exit 1
        ;;
esac

exit 0
