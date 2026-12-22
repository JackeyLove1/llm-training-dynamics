"""Manually publish the local, tested VitePress build to the existing CML CPU host."""
import argparse
import hashlib
import io
import json
import shlex
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "intranet.json"
if not CONFIG.is_file():
    raise SystemExit("Copy deploy/intranet.example.json to deploy/intranet.json and set your deployment paths.")
INTRANET = json.loads(CONFIG.read_text())
HOST = INTRANET["sshHost"]
DEST = INTRANET["deployRoot"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def package(shared=False):
    dist = HERE.parent / (".vitepress/dist-intranet" if shared else ".vitepress/dist")
    files = {}
    for path in sorted(dist.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlinks are not allowed: {path}")
        if not path.is_file():
            continue
        name = path.relative_to(dist)
        if any(part.startswith(".") for part in name.parts):
            continue
        if path.suffix not in {".js", ".css", ".html", ".json", ".woff2", ".ico", ".svg"}:
            raise ValueError(f"Unexpected asset: {name}")
        files[str(name)] = path.read_bytes()
    home = "home.html" if shared else "index.html"
    if not {home, "404.html", "lab.html", "guide.html"} <= files.keys():
        raise ValueError("Build the selected site first")
    if shared:
        base = ("/view" + INTRANET["directory"] + "/").encode()
        if base + b"home.html" not in files[home]:
            raise ValueError("Rebuild the intranet site for the configured directory")
    manifest = json.dumps({key: sha(value) for key, value in files.items()}).encode()
    payload = {"manifest.json": manifest}
    if not shared:
        payload["serve.py"] = (HERE / "serve.py").read_bytes()
    payload.update({"public/" + name: data for name, data in files.items()})
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz", compresslevel=5) as tar:
        for name, data in payload.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o600
            tar.addfile(info, io.BytesIO(data))
    prefix = "intranet-" if shared else "site-"
    version = prefix + sha(manifest + payload.get("serve.py", b""))[:16]
    return version, archive.getvalue(), len(files)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--intranet", action="store_true", help="Publish through the existing CML HTML viewer")
    shared = parser.parse_args().intranet
    version, data, count = package(shared)
    print(f"{HOST} → {version} ({count} assets, {len(data):,} bytes packed)", flush=True)
    script = (HERE / "activate.sh").read_text()
    args = ["bash", "-c", script, "publish", DEST, version, sha(data)]
    if shared:
        args.append(INTRANET["directory"])
    command = shlex.join(args)
    result = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                             HOST, command], input=data, stdout=subprocess.PIPE, check=True)
    print(result.stdout.decode(), end="")
    if f"Ready {version}".encode() not in result.stdout.splitlines():
        raise RuntimeError("No matching release confirmation from CML")
    if shared:
        print(INTRANET["origin"] + "/view" + INTRANET["directory"] + "/home.html")


if __name__ == "__main__":
    main()
