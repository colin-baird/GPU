#!/usr/bin/env bash
# Opt-in gate for real_long tests. These sweeps take hours and hold multi-GB
# memory maps, so label filtering alone (-LE real_long) is not enough: any
# direct ctest invocation (bare `ctest`, `ctest -j`, `ctest -R gpt2`) would
# still pick them up. This wrapper turns every non-opted-in invocation into an
# instant ctest SKIP (exit 77, matching SKIP_RETURN_CODE) regardless of how
# the test was selected. The `check-long` target sets the opt-in variable.
set -u
if [ "${GPU_RUN_LONG_TESTS:-}" != "1" ]; then
    echo "SKIP: this is a real_long test (multi-hour inference sweep) and runs only on explicit opt-in."
    echo "Run it via 'cmake --build <build-dir> --target check-long',"
    echo "or set GPU_RUN_LONG_TESTS=1 in the environment of a direct ctest invocation."
    exit 77
fi
exec "$@"
