#!/usr/bin/env bash
# Reconnect from this Mac, and start the last verified release after a CPU reboot.
set -euo pipefail
cd "$(dirname "$0")"
host=$(python3 -c 'import json; print(json.load(open("intranet.json"))["sshHost"])')
dest=$(python3 -c 'import json; print(json.load(open("intranet.json"))["deployRoot"])')
[[ "$host" =~ ^[[:alnum:]][[:alnum:]_.@-]*$ && "$dest" =~ ^/[[:alnum:]_./-]+$ ]] ||
  { echo "请检查部署主机名和绝对路径" >&2; exit 1; }
port=8794
origin=http://127.0.0.1:$port
forward=127.0.0.1:$port:127.0.0.1:8794
ssh_args=(-o BatchMode=yes -o ConnectTimeout=15)
version=$(ssh -T "${ssh_args[@]}" "$host" "bash -s -- '$dest'" <<'REMOTE'
set -euo pipefail
umask 077
cd "$1"
test -f current/serve.py
if ! tmux -L llm-training-dynamics has-session -t '=site' 2>/dev/null; then
  tmux -L llm-training-dynamics new-session -d -s site -c "$PWD" \
    'exec python3 -u current/serve.py >>server.log 2>&1'
fi
release=$(basename "$(readlink current)")
for i in {1..60}; do
  if curl --noproxy '*' -fsI --max-time 2 http://127.0.0.1:8794/ 2>/dev/null |
      tr -d '\r' | grep -Fxq "X-Site-Release: $release"; then
    echo "$release"
    exit 0
  fi
  sleep 0.25
done
echo "CML 站点未就绪，请检查 $PWD/server.log" >&2
exit 1
REMOTE
)
[[ "$version" =~ ^site-[a-f0-9]{16}$ ]] || { echo "无法确认 CML 版本" >&2; exit 1; }
healthy() {
  curl --noproxy '*' -fsI --max-time 3 "$origin/" 2>/dev/null | tr -d '\r' |
    grep -Fxq "X-Site-Release: $version"
}
if ! healthy; then
  if ! ssh -O forward -L "$forward" "$host" 2>/dev/null; then
    ssh -fNT "${ssh_args[@]}" -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
      -o ServerAliveCountMax=3 -L "$forward" "$host"
  fi
fi
for i in {1..40}; do
  if healthy; then
    echo "$origin/  ($host · $version)"
    exit 0
  fi
  sleep 0.25
done
echo "未能通过本机 $port 端口访问 $host 的 $version，请检查端口占用和远端 server.log" >&2
exit 1
