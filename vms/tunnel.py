"""Public link to the demo server through a Cloudflare quick tunnel, with a watchdog (T09).

Quick tunnels (trycloudflare.com) sometimes die (HTTP 530) and never recover.
The watchdog notices this and starts a fresh tunnel with a NEW link.

Safety rule: only one cloudflared process at a time. Every start/stop happens
while holding `_lock`, and a start first stops any old tunnel to the same port.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time

import requests

CLOUDFLARED = "/content/cloudflared"
DOWNLOAD_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
LOG_PATH = "/content/cloudflared.log"
URL_PATTERN = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")

_lock = threading.Lock()          # guards _proc/_url: never two cloudflared processes
_proc: subprocess.Popen | None = None
_url: str | None = None
_options: dict = {}               # binary/log path of the last start, reused by the watchdog
_watcher: threading.Thread | None = None
_stop = threading.Event()


def ensure_cloudflared(path: str = CLOUDFLARED) -> str:
    """Download the cloudflared program once (about 40 MB) and make it executable."""
    if not os.path.exists(path):
        response = requests.get(DOWNLOAD_URL, timeout=300)
        response.raise_for_status()
        with open(path, "wb") as f:
            f.write(response.content)
        os.chmod(path, 0o755)
    return path


def current_url() -> str | None:
    return _url


def _stop_locked(port: int) -> None:
    """Stop our tunnel, plus any tunnel to this port left by an earlier run of the notebook cell."""
    global _proc, _url
    if _proc is not None and _proc.poll() is None:
        _proc.terminate()
        try:
            _proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _proc.kill()
    _proc, _url = None, None
    subprocess.run(["pkill", "-f", f"tunnel --url http://localhost:{port}"], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop_tunnel(port: int = 8000) -> None:
    with _lock:
        _stop_locked(port)


def start_tunnel(port: int = 8000, binary: str = CLOUDFLARED, log_path: str = LOG_PATH,
                 timeout: float = 60.0) -> str:
    """Start cloudflared (stopping any old one first) and return the public https link."""
    global _proc, _url
    with _lock:
        _stop_locked(port)
        _options.update(binary=binary, log_path=log_path, timeout=timeout)
        log = open(log_path, "w")              # fresh log, so we never read an old link
        _proc = subprocess.Popen([binary, "tunnel", "--url", f"http://localhost:{port}"],
                                 stdout=log, stderr=subprocess.STDOUT)
        deadline = time.time() + timeout
        while time.time() < deadline:
            with open(log_path) as f:
                found = URL_PATTERN.search(f.read())
            if found:
                _url = found.group(0)
                return _url
            if _proc.poll() is not None:
                raise RuntimeError(f"cloudflared stopped; see {log_path}")
            time.sleep(0.5)
        _stop_locked(port)
        raise RuntimeError(f"No tunnel link after {timeout:.0f} s; see {log_path}")


def _healthy(url: str) -> bool:
    """True if <url> answers 200 within 5 s."""
    try:
        return requests.get(url, timeout=5).status_code == 200
    except requests.RequestException:
        return False


def _announce(text_html: str, text_plain: str) -> None:
    """Big text in the notebook when possible, plain print otherwise."""
    print(text_plain, flush=True)
    try:
        from IPython.display import HTML, display
        display(HTML(text_html))
    except Exception:
        pass


def _watch(port: int, interval: float) -> None:
    failures, reported_down = 0, False
    while not _stop.wait(interval):
        url = _url
        if url and _healthy(f"{url}/api/health"):
            failures, reported_down = 0, False
            continue
        failures += 1
        if failures < 2:                       # one failed check can be a hiccup
            continue
        failures = 0
        if _healthy(f"http://localhost:{port}/api/health"):
            try:
                new = start_tunnel(port, **_options)
                reported_down = False
                _announce(f"<h2>The old link died. New link: <a href='{new}' target='_blank'>{new}</a></h2>",
                          f"The old link died. New link: {new}")
            except Exception as exc:
                print(f"Could not restart the tunnel: {exc}", flush=True)
        elif not reported_down:                # say it once, not every 40 s
            reported_down = True
            _announce("<h2>Server is down — re-run the start cell.</h2>", "Server is down — re-run the start cell.")


def watch_tunnel(port: int = 8000, interval: float = 20.0) -> threading.Thread:
    """Start the watchdog (daemon thread). Running it again does not start a second watchdog."""
    global _watcher
    if _watcher is not None and _watcher.is_alive():
        return _watcher
    _stop.clear()
    _watcher = threading.Thread(target=_watch, args=(port, interval), daemon=True, name="tunnel-watchdog")
    _watcher.start()
    return _watcher


def stop_watch(timeout: float = 5.0) -> None:
    """Stop the watchdog thread (used by tests)."""
    global _watcher
    _stop.set()
    if _watcher is not None:
        _watcher.join(timeout)
    _watcher = None
