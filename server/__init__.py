"""Pinned TypeDB vector-search snapshot: fetch (server.fetch) and supervise (server.ctl). See server/README.md."""
import json
import platform
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent
PIN_PATH = SERVER_DIR / "pin.json"
DIST_DIR = SERVER_DIR / "dist"
PLATFORMS = ("linux-arm64", "linux-x86_64", "mac-arm64")


def load_pin() -> dict:
    with open(PIN_PATH) as f:
        return json.load(f)


def detect_platform() -> str:
    """The pin's platform name for this machine, e.g. 'linux-arm64' or 'mac-arm64'."""
    system = {"Linux": "linux", "Darwin": "mac"}.get(platform.system())
    machine = {"aarch64": "arm64", "arm64": "arm64", "x86_64": "x86_64", "amd64": "x86_64", "AMD64": "x86_64"}.get(
        platform.machine())
    name = "%s-%s" % (system, machine)
    if system is None or machine is None or name not in PLATFORMS:
        raise SystemExit("unsupported platform %s/%s; the pin has %s (on Apple Silicon, use an arm64 Python, not one "
                         "running under Rosetta)" % (platform.system(), platform.machine(), ", ".join(PLATFORMS)))
    return name


def install_dir(pin: dict, plat: str) -> Path:
    """Where server.fetch extracts the archive: server/dist/<sha12>/<platform>/ (top-level archive dir stripped)."""
    return DIST_DIR / pin["pinned"]["sha12"] / plat
