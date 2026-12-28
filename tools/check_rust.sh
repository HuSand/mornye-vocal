#!/usr/bin/env bash
# The Rust checks for CI: the same as scripts/check_rust_backend.sh, except for four tests.
#
# These four depend on timing and fail now and then in the official code too: all tests together
# fail in one of three runs on two cores, one of these alone in at most 2 of 100. So they run on
# their own, up to three times. Really broken, they fail every time. No other test is repeated.
set -euo pipefail
cd "$(dirname "$0")/../rust_backend"

timing=(
  a_busy_port_falls_back_and_the_choice_is_persisted
  a_replayed_or_late_finish_fails
  stopping_closes_websockets
  websocket_sessions_forward_and_receive_messages
)

cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked -- "${timing[@]/#/--skip=}"

failed=0
for name in "${timing[@]}"; do
  passed=no
  for try in 1 2 3; do
    # "1 passed": a renamed test would match nothing and must not count as passed.
    if out=$(cargo test -p mornye-link --test server --locked -- --exact "$name" 2>&1) && grep -q ' 1 passed' <<<"$out"; then
      echo "$name passed (try $try)"
      passed=yes
      break
    fi
    echo "$out"
    echo "::warning title=Timing test failed::$name, try $try of 3"
  done
  if [ "$passed" = no ]; then
    echo "::error title=Rust test::$name failed three times"
    failed=1
  fi
done
exit "$failed"
