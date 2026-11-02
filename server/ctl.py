"""Supervise the pinned TypeDB vector-search server (Linux and macOS).

    python -m server.ctl start [--profile | --rust-log SPEC] [--timeout SECONDS]
    python -m server.ctl stop [--timeout SECONDS]
    python -m server.ctl restart [start options]
    python -m server.ctl status
    python -m server.ctl logs [-n LINES]

The server runs as a copy of the snapshot's binary named `tam_typedb_srv`, so no other supervisor or watchdog
matches it. Data lives in var/typedb/data, logs in var/typedb/logs, the PID in var/typedb/server.pid.
`stop` signals only the PID in that file, and only after checking that the process really is `tam_typedb_srv`.
"""
import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from server import detect_platform, install_dir, load_pin
from tam import config

BIN_NAME = "tam_typedb_srv"  # 14 chars: Linux truncates /proc/<pid>/comm to 15, macOS p_comm to 16
RUN_DIR = config.VAR_DIR / "typedb"
DATA_DIR = RUN_DIR / "data"
LOG_DIR = RUN_DIR / "logs"
PID_FILE = RUN_DIR / "server.pid"
OUT_LOG = LOG_DIR / "server.out"
HTTP_ADDR = urlparse(config.TYPEDB_HTTP).netloc
GRPC_ADDR = config.TYPEDB_GRPC
if not HTTP_ADDR or ":" not in GRPC_ADDR:
    raise SystemExit("TAM_TYPEDB_HTTP must look like http://host:port and TAM_TYPEDB_GRPC like host:port")
PROFILE_RUST_LOG = "info,database=trace,query=trace"  # per-query execution profiles in server.out

FLAGS = [
    *([] if os.environ.get("TAM_TYPEDB_DIST") else ["--experimental-vector-search-enabled=true"]),  # alpha-only flag
    "--development-mode.enabled=true",
    "--diagnostics.reporting.metrics=false",
    "--diagnostics.reporting.errors=false",
    "--diagnostics.monitoring.enabled=false",
]


# ------------------------------------------------------------------------------------------------ process checks
def read_pid() -> Optional[int]:
    try:
        return int(PID_FILE.read_text().strip())
    except (FileNotFoundError, ValueError):
        return None


def _proc_name_and_state(pid: int) -> Optional[tuple[str, str]]:
    """(process name, state letter) or None if there is no such process."""
    if sys.platform.startswith("linux"):
        try:
            name = Path("/proc/%d/comm" % pid).read_text().strip()
            state = Path("/proc/%d/stat" % pid).read_text().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError, IndexError, PermissionError):
            return None
        return name, state
    r = subprocess.run(["ps", "-p", str(pid), "-o", "stat=", "-o", "comm="], capture_output=True, text=True)
    out = r.stdout.strip()
    if r.returncode != 0 or not out:
        return None
    state, _, comm = out.partition(" ")
    return os.path.basename(comm.strip()), state[:1]


def _proc_args(pid: int) -> Optional[str]:
    """The process's command line, or None."""
    if sys.platform.startswith("linux"):
        try:
            return Path("/proc/%d/cmdline" % pid).read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            return None
    r = subprocess.run(["ps", "-ww", "-p", str(pid), "-o", "args="], capture_output=True, text=True)  # -ww: no truncation
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def is_ours(pid: Optional[int]) -> bool:
    """True if pid is a live (non-zombie) process running our renamed server binary on our data directory.
    The data-directory check rejects another checkout's tam_typedb_srv that happens to reuse a stale PID."""
    if pid is None:
        return False
    ns = _proc_name_and_state(pid)
    if ns is None:
        return False
    name, state = ns
    if name not in (BIN_NAME, BIN_NAME[:15]) or state == "Z":
        return False
    args = _proc_args(pid)
    return args is not None and ("--storage.data-directory=%s" % DATA_DIR) in args


def _reap(pid: int) -> None:
    try:  # only succeeds when this process started the server (e.g. restart inside a script)
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass


def health(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen("http://%s/health" % HTTP_ADDR, timeout=timeout) as r:
            return r.status < 300
    except Exception:
        return False


def server_version() -> Optional[str]:
    try:
        import json
        with urllib.request.urlopen("http://%s/v1/version" % HTTP_ADDR, timeout=2) as r:
            v = json.load(r)
        return "%s %s" % (v.get("distribution"), v.get("version"))
    except Exception:
        return None


def _port_listening(addr: str) -> bool:
    """True if something accepts connections on addr. (A test bind is unreliable on macOS, where SO_REUSEADDR lets a
    specific-address bind succeed next to a wildcard listener.)"""
    host, port = addr.rsplit(":", 1)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex((host, int(port))) == 0


# ------------------------------------------------------------------------------------------------ binary
def binary_path() -> Path:
    """The renamed server binary, fetching and copying it on first use."""
    override = os.environ.get("TAM_TYPEDB_DIST")  # another distribution, e.g. a TypeDB release, for comparisons
    if override:
        src = Path(override) / "server" / "typedb_server_bin"
        if not src.exists():
            raise SystemExit("TAM_TYPEDB_DIST has no server/typedb_server_bin: %s" % override)
        dst = src.with_name(BIN_NAME)
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        return dst
    pin = load_pin()
    plat = detect_platform()
    root = install_dir(pin, plat)
    src = root / "server" / "typedb_server_bin"
    if not src.exists():
        from server.fetch import fetch
        print("snapshot not fetched yet; fetching %s" % plat, flush=True)
        fetch(plat)
    dst = src.with_name(BIN_NAME)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dst)  # a copy, not a symlink: the process name must be BIN_NAME on both OSes
    return dst


# ------------------------------------------------------------------------------------------------ commands
def tail(path: Path, n: int) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 200 * n))
            lines = f.read().decode(errors="replace").splitlines()
    except FileNotFoundError:
        return "(no %s)" % path
    return "\n".join(lines[-n:])


def start(rust_log: Optional[str] = None, timeout: float = 180.0) -> int:
    pid = read_pid()
    if is_ours(pid):
        if health():
            print("already running: pid %d, http %s" % (pid, HTTP_ADDR))
            return 0
        print("pid %d is running but not healthy yet; waiting" % pid, flush=True)
        if _wait_healthy(None, timeout, pid=pid):
            return 0
        print("pid %d did not become healthy; last log lines:\n%s" % (pid, tail(OUT_LOG, 30)))
        return 1
    if pid is not None:
        print("removing stale pid file (pid %d is not %s)" % (pid, BIN_NAME))
        PID_FILE.unlink(missing_ok=True)
    for addr in (HTTP_ADDR, GRPC_ADDR):
        if _port_listening(addr):
            print("port %s is in use by a process this tool did not start; not starting" % addr)
            return 1
    binary = binary_path()
    for d in (DATA_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    args = [str(binary), "--config=%s" % (binary.parent / "config.yml"),
            "--server.listen-address=%s" % GRPC_ADDR,
            "--server.http.listen-address=%s" % HTTP_ADDR,
            "--storage.data-directory=%s" % DATA_DIR,
            "--logging.directory=%s" % LOG_DIR] + FLAGS
    env = dict(os.environ)
    env["RUST_BACKTRACE"] = "1"
    if rust_log:
        env["RUST_LOG"] = rust_log
    else:
        env.pop("RUST_LOG", None)
    with open(OUT_LOG, "ab") as out:
        out.write(("\n===== start %s rust_log=%s\n%s\n" % (
            time.strftime("%Y-%m-%dT%H:%M:%S"), rust_log, " ".join(args))).encode())
        out.flush()
        p = subprocess.Popen(args, cwd=binary.parent, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                             env=env, start_new_session=True)
    PID_FILE.write_text("%d\n" % p.pid)
    t0 = time.time()
    if not _wait_healthy(p, timeout):
        print("server did not become healthy; last log lines:\n%s" % tail(OUT_LOG, 30))
        if p.poll() is None and is_ours(p.pid):
            p.terminate()
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        PID_FILE.unlink(missing_ok=True)
        return 1
    print("started pid %d in %.1fs: %s, grpc %s, http %s, data %s" % (
        p.pid, time.time() - t0, server_version() or "?", GRPC_ADDR, HTTP_ADDR, DATA_DIR))
    return 0


def _wait_healthy(p: Optional[subprocess.Popen], timeout: float, pid: Optional[int] = None) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if health():
            return True
        if p is not None and p.poll() is not None:
            print("server exited during startup with code %s" % p.returncode)
            return False
        if pid is not None and not is_ours(pid):
            print("pid %d exited before becoming healthy" % pid)
            return False
        time.sleep(0.3)
    return False


def _signal(pid: int, sig: int) -> bool:
    """Send sig; False if the process is already gone."""
    try:
        os.kill(pid, sig)
        return True
    except ProcessLookupError:
        return False


def stop(timeout: float = 60.0) -> int:
    pid = read_pid()
    if pid is None:
        print("not running (no pid file)")
        return 0
    if not is_ours(pid):
        print("not running (stale pid file: pid %d is not %s); removed" % (pid, BIN_NAME))
        PID_FILE.unlink(missing_ok=True)
        return 0
    try:
        _signal(pid, signal.SIGTERM)
    except PermissionError:
        print("pid %d belongs to another user; not stopping it (pid file kept)" % pid)
        return 1
    deadline = time.time() + timeout
    while time.time() < deadline:
        _reap(pid)
        if not is_ours(pid):
            break
        time.sleep(0.2)
    else:
        if is_ours(pid):  # re-verify the name right before escalating
            print("no exit after SIGTERM for %.0fs; sending SIGKILL" % timeout)
            _signal(pid, signal.SIGKILL)
            time.sleep(1.0)
            _reap(pid)
    PID_FILE.unlink(missing_ok=True)
    print("stopped pid %d" % pid)
    return 0


def status() -> int:
    pid = read_pid()
    alive = is_ours(pid)
    healthy = health()
    print("pid       %s (%s)" % (pid, "running" if alive else "not running"))
    print("health    %s" % ("ok" if healthy else "down"))
    if healthy:
        print("version   %s" % server_version())
    pin = load_pin()["pinned"]
    if os.environ.get("TAM_TYPEDB_DIST"):
        print("build     %s (TAM_TYPEDB_DIST; not the pinned snapshot)" % os.environ["TAM_TYPEDB_DIST"])
    else:
        print("build     %s (%s, %s)" % (pin["sha12"], pin["pr"], pin["reports_version"]))
    print("grpc      %s\nhttp      %s" % (GRPC_ADDR, HTTP_ADDR))
    print("data      %s\nlogs      %s" % (DATA_DIR, LOG_DIR))
    if healthy and not alive:
        print("note: something answers on %s but it is not a server this tool started" % HTTP_ADDR)
    return 0 if (alive and healthy) else (1 if alive else 3)


def logs(n: int) -> int:
    print("==> %s <==\n%s" % (OUT_LOG, tail(OUT_LOG, n)))
    others = sorted((p for p in LOG_DIR.glob("*") if p.is_file() and p != OUT_LOG), key=lambda p: p.stat().st_mtime)
    if others:
        print("\n==> %s <==\n%s" % (others[-1], tail(others[-1], n)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m server.ctl", description="Supervise the pinned TypeDB server.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("start", "restart"):
        sp = sub.add_parser(name)
        g = sp.add_mutually_exclusive_group()
        g.add_argument("--profile", action="store_true", help="RUST_LOG=%s (query execution profiles)" % PROFILE_RUST_LOG)
        g.add_argument("--rust-log", default=None, help="RUST_LOG for the server")
        sp.add_argument("--timeout", type=float, default=180.0, help="seconds to wait for health")
    sub.add_parser("stop").add_argument("--timeout", type=float, default=60.0, help="seconds before SIGKILL")
    sub.add_parser("status")
    sub.add_parser("logs").add_argument("-n", type=int, default=40)
    a = ap.parse_args(argv)
    if a.cmd in ("start", "restart"):
        rust_log = PROFILE_RUST_LOG if a.profile else a.rust_log
        if a.cmd == "restart" and stop() != 0:  # stop uses its default 60 s timeout
            return 1
        return start(rust_log=rust_log, timeout=a.timeout)
    if a.cmd == "stop":
        return stop(a.timeout)
    if a.cmd == "status":
        return status()
    return logs(a.n)


if __name__ == "__main__":
    sys.exit(main())
