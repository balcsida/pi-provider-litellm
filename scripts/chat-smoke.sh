#!/usr/bin/env bash
# Chats once over each protocol against the mock proxy, with a real host: scripts/chat-smoke.sh npx pi -e .
set -euo pipefail

work="$(mktemp -d)"
# Its own agent directory, so a local run never reads or changes the developer's setup.
export PI_CODING_AGENT_DIR="$work/agent" LITELLM_BASE_URL=http://127.0.0.1:48417 LITELLM_API_KEY=test-key

(cd pig/tools/mockproxy && go build -o "$work/mockproxy" .)
"$work/mockproxy" -addr "${LITELLM_BASE_URL#http://}" -key "$LITELLM_API_KEY" > "$work/log" 2>&1 &
proxy=$!
trap 'kill "$proxy"; rm -rf "$work"' EXIT
curl --retry 30 --retry-delay 1 --retry-connrefused --connect-timeout 1 --max-time 3 -fsS \
  "$LITELLM_BASE_URL/health/liveliness" > /dev/null

for model in mock-chat mock-responses mock-claude; do
  reply="$("$@" --model "litellm/$model" -p "say hi")"
  echo "$model: $reply"
  grep -q 'mock reply to:' <<< "$reply"
done
# The reply alone would not show which protocol carried it.
for path in /v1/chat/completions /v1/responses /v1/messages; do
  grep -q "POST $path" "$work/log"
done
