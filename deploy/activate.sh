#!/usr/bin/env bash
# Called by publish.py over SSH, with a gzipped tarball on stdin.
set -euo pipefail
umask 077
root=$1
version=$2
digest=$3
mkdir -p "$root/releases"
cd "$root"
exec 9>.publish.lock
flock -n 9
dir="releases/$version"
if [[ ! -d "$dir" ]]; then
  stage=$(mktemp -d .incoming.XXXXXXXX)
  cat > "$stage/archive.tgz"
  printf '%s  %s\n' "$digest" "$stage/archive.tgz" | sha256sum --check -
  tar -xzf "$stage/archive.tgz" -C "$stage"
  rm "$stage/archive.tgz"
  mv -T "$stage" "$dir"
else
  cat >/dev/null
fi
if [[ "$version" == intranet-* ]]; then
  # Only the built articles and assets are linked. No changes to the shared
  # CML viewer, the private tmux server or its current symlink are needed.
  share=$4
  [[ "$version" =~ ^intranet-[a-f0-9]{16}$ ]]
  [[ "$(dirname "$share")" == "$(dirname "$root")" ]]
  if [[ -e "$share" || -L "$share" ]]; then
    [[ -L "$share" && "$(readlink "$share")" == "$root"/releases/intranet-*/public ]] ||
      { echo "Refusing to replace an unrelated path: $share" >&2; exit 1; }
  fi
  (cd "$dir" && python3 - <<'PY'
from hashlib import sha256
from pathlib import Path
import json
content = Path('manifest.json').read_bytes()
if Path.cwd().name != 'intranet-' + sha256(content).hexdigest()[:16]:
    raise ValueError('Manifest does not match release')
files = json.loads(content)
paths = list(Path('public').rglob('*'))
if any(p.is_symlink() for p in paths) or {str(p.relative_to('public')) for p in paths if p.is_file()} != files.keys():
    raise ValueError('Unexpected files in release')
for name, digest in files.items():
    if sha256((Path('public') / name).read_bytes()).hexdigest() != digest:
        raise ValueError('Checksum mismatch: ' + name)
print('Verified', len(files), 'static files')
PY
  )
  ln -s "$root/$dir/public" ".share-$$"
  mv -Tf ".share-$$" "$share"
  test -f "$share/home.html"
  echo "Ready $version"
  exit 0
fi
(cd "$dir" && python3 -B -c 'from serve import load_site, Path; load_site(Path.cwd())')
session=(tmux -L llm-training-dynamics)
pid=
if "${session[@]}" has-session -t '=site' 2>/dev/null; then
  pid=$("${session[@]}" display-message -p -t '=site:' '#{pane_pid}')
  test "$(readlink "/proc/$pid/cwd")" = "$root"
  test "$(tr '\0' ' ' < "/proc/$pid/cmdline")" = 'python3 -u current/serve.py '
  cmp current/serve.py "$dir/serve.py" || { echo 'Server code changed. Restart required.' >&2; exit 1; }
fi
previous=$(readlink current || true)
switch_to() {
  ln -s "$1" ".next-$$"
  mv -Tf ".next-$$" current
}
switch_to "$dir"
if [[ -n "$pid" ]]; then
  kill -HUP "$pid"
else
  "${session[@]}" new-session -d -s site -c "$root" 'exec python3 -u current/serve.py >>server.log 2>&1' 9>&-
fi
for i in {1..60}; do
  if curl --noproxy '*' -fsI --max-time 2 http://127.0.0.1:8794/ 2>/dev/null |
      tr -d '\r' | grep -Fxq "X-Site-Release: $version"; then
    echo "Ready $version"
    exit 0
  fi
  sleep 0.25
done
if [[ -n "$previous" ]]; then
  switch_to "$previous"
  if [[ -n "$pid" ]]; then kill -HUP "$pid"; fi
fi
echo "Release verification failed. Check $root/server.log" >&2
exit 1
