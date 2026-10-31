"""Download, verify and unpack the pinned TypeDB snapshot for this machine.

    python -m server.fetch [--platform auto|linux-arm64|linux-x86_64|mac-arm64] [--force]

Result: server/dist/<sha12>/<platform>/{server/typedb_server_bin, server/config.yml, console/, ...}.
Idempotent: a stamp file records the verified archive sha256, and a second run does nothing.
"""
import argparse
import hashlib
import http.client
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from server import DIST_DIR, PLATFORMS, detect_platform, install_dir, load_pin

STAMP = ".fetched"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, size: int) -> None:
    part = dest.with_name(dest.name + ".part")
    # The CDN answers 403 to urllib's default User-Agent.
    req = urllib.request.Request(url, headers={"User-Agent": "tam-server-fetch/1 (+python urllib)"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if part.stat().st_size != size:
            raise OSError("short download: %d of %d bytes" % (part.stat().st_size, size))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise SystemExit("404 for %s: is the pinned URL right?" % url)
        _curl(url, part, "urllib got HTTP %d" % e.code)
    except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
        # e.g. a Python build on macOS without a CA bundle; curl uses the system one
        _curl(url, part, "urllib failed (%s)" % e)
    if part.stat().st_size != size:
        raise SystemExit("download of %s is %d bytes, pinned size %d" % (url, part.stat().st_size, size))
    part.replace(dest)


def _curl(url: str, part: Path, why: str) -> None:
    if shutil.which("curl") is None:
        raise SystemExit("%s and curl is not installed" % why)
    print("%s; retrying with curl" % why, flush=True)
    r = subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(part), url])
    if r.returncode != 0:
        raise SystemExit("curl failed with exit code %d for %s" % (r.returncode, url))


def extract(archive: Path, kind: str, target: Path) -> None:
    """Unpack into target, dropping the archive's single top-level directory."""
    tmp = target.with_name(".tmp-" + target.name)
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    if kind == "tar.gz":
        with tarfile.open(archive) as t:
            t.extractall(tmp, filter="data")
    elif kind == "zip":
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                out = Path(z.extract(info, tmp))
                mode = (info.external_attr >> 16) & 0o777
                if mode and not info.is_dir():
                    out.chmod(mode)  # zipfile drops permissions; the binaries need their exec bits
    else:
        raise SystemExit("unknown archive kind %r" % kind)
    tops = [p for p in tmp.iterdir() if p.name != "__MACOSX"]
    if len(tops) != 1 or not tops[0].is_dir():
        raise SystemExit("unexpected archive layout: %s" % [p.name for p in tops])
    if target.exists():
        shutil.rmtree(target)
    tops[0].replace(target)
    shutil.rmtree(tmp)


def fetch(plat: str, force: bool = False) -> Path:
    pin = load_pin()
    spec = pin["platforms"][plat]
    target = install_dir(pin, plat)
    stamp = target / STAMP
    server_bin = target / "server" / "typedb_server_bin"
    if not force and stamp.exists() and server_bin.exists() and stamp.read_text().strip() == spec["sha256"]:
        print("already fetched: %s (%s)" % (target, pin["pinned"]["sha12"]))
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    archive = target.parent / spec["url"].rsplit("/", 1)[1]
    if not archive.exists() or sha256_file(archive) != spec["sha256"]:
        print("downloading %s (%.1f MB)" % (spec["url"], spec["size"] / 1e6), flush=True)
        download(spec["url"], archive, spec["size"])
    got = sha256_file(archive)
    if got != spec["sha256"]:
        archive.unlink()
        raise SystemExit("sha256 mismatch for %s: got %s, pinned %s" % (archive.name, got, spec["sha256"]))
    print("sha256 ok %s" % got)
    extract(archive, spec["archive"], target)
    if not os.access(server_bin, os.X_OK):
        server_bin.chmod(0o755)
    got_bin = sha256_file(server_bin)
    if got_bin != spec["server_bin_sha256"]:
        raise SystemExit("server binary sha256 mismatch: got %s, pinned %s" % (got_bin, spec["server_bin_sha256"]))
    stamp.write_text(spec["sha256"] + "\n")
    archive.unlink()  # the stamp records what was verified; re-run with --force to download again
    print("installed %s" % target)
    return target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m server.fetch", description=__doc__.split("\n\n")[0])
    ap.add_argument("--platform", default="auto", choices=("auto",) + PLATFORMS)
    ap.add_argument("--force", action="store_true", help="download and unpack again even if already present")
    a = ap.parse_args(argv)
    plat = detect_platform() if a.platform == "auto" else a.platform
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    fetch(plat, force=a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
