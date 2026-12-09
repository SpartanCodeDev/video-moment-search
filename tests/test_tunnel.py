"""Tests for vms/tunnel.py with a fake cloudflared (offline, no real tunnel)."""
import os
import threading
import time

import pytest

from vms import tunnel

PORT = 18765


@pytest.fixture
def fake_binary(tmp_path):
    """A stand-in for cloudflared: prints a new trycloudflare link (unique per process), then waits."""
    path = tmp_path / "cloudflared"
    path.write_text('#!/bin/sh\necho "INF |  https://fake-$$.trycloudflare.com  |"\nexec sleep 300\n')
    os.chmod(path, 0o755)
    yield str(path)
    tunnel.stop_watch()
    tunnel.stop_tunnel(PORT)


def _start(fake_binary, tmp_path):
    return tunnel.start_tunnel(PORT, binary=fake_binary, log_path=str(tmp_path / "cf.log"), timeout=10)


def test_start_returns_link_and_restart_replaces_process(fake_binary, tmp_path):
    url1 = _start(fake_binary, tmp_path)
    proc1 = tunnel._proc
    assert url1.startswith("https://fake-") and url1.endswith(".trycloudflare.com")
    url2 = _start(fake_binary, tmp_path)
    assert url2 != url1 and tunnel.current_url() == url2
    assert proc1.poll() is not None                     # old process stopped
    assert tunnel._proc.poll() is None                  # new one running


def test_parallel_starts_leave_one_process(fake_binary, tmp_path):
    procs = []
    original = tunnel.subprocess.Popen

    def spy(*args, **kwargs):
        p = original(*args, **kwargs)
        procs.append(p)
        return p

    tunnel.subprocess.Popen = spy
    try:
        threads = [threading.Thread(target=_start, args=(fake_binary, tmp_path / str(i))) for i in range(3)]
        for i, t in enumerate(threads):
            (tmp_path / str(i)).mkdir()
            t.start()
        for t in threads:
            t.join(30)
    finally:
        tunnel.subprocess.Popen = original
    tunnels = [p for p in procs if p.args[0] == fake_binary]          # ignore the pkill helper calls
    assert len(tunnels) == 3
    assert sum(p.poll() is None for p in tunnels) == 1


def test_watchdog_restarts_dead_tunnel(fake_binary, tmp_path, monkeypatch):
    url1 = _start(fake_binary, tmp_path)
    proc1 = tunnel._proc
    monkeypatch.setattr(tunnel, "_healthy", lambda url: url.startswith("http://localhost"))  # public link dead
    tunnel.watch_tunnel(PORT, interval=0.05)
    for _ in range(200):
        if tunnel.current_url() not in (None, url1):
            break
        time.sleep(0.05)
    tunnel.stop_watch()
    assert tunnel.current_url() not in (None, url1)
    assert proc1.poll() is not None and tunnel._proc.poll() is None


def test_watchdog_reports_server_down_once(fake_binary, tmp_path, monkeypatch, capsys):
    url1 = _start(fake_binary, tmp_path)
    monkeypatch.setattr(tunnel, "_healthy", lambda url: False)                          # everything dead
    tunnel.watch_tunnel(PORT, interval=0.02)
    time.sleep(0.6)
    tunnel.stop_watch()
    out = capsys.readouterr().out
    assert out.count("Server is down — re-run the start cell.") == 1
    assert tunnel.current_url() == url1                                                  # no restart


def test_watchdog_quiet_while_healthy(fake_binary, tmp_path, monkeypatch, capsys):
    url1 = _start(fake_binary, tmp_path)
    monkeypatch.setattr(tunnel, "_healthy", lambda url: True)
    tunnel.watch_tunnel(PORT, interval=0.02)
    time.sleep(0.3)
    tunnel.stop_watch()
    assert tunnel.current_url() == url1 and capsys.readouterr().out == ""


def test_only_one_watchdog(fake_binary, monkeypatch):
    monkeypatch.setattr(tunnel, "_healthy", lambda url: True)
    first = tunnel.watch_tunnel(PORT, interval=0.05)
    assert tunnel.watch_tunnel(PORT, interval=0.05) is first


def test_start_fails_cleanly_without_link(tmp_path):
    bad = tmp_path / "bad"
    bad.write_text("#!/bin/sh\necho no link here\nexit 1\n")
    os.chmod(bad, 0o755)
    with pytest.raises(RuntimeError):
        tunnel.start_tunnel(PORT, binary=str(bad), log_path=str(tmp_path / "log"), timeout=5)
    assert tunnel.current_url() is None
