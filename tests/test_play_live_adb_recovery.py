from __future__ import annotations

import subprocess
import types

from hog26.play_live import (
    _adb_device_ready,
    _is_adb_device_lost_error,
    _restart_adb_server,
)


def _fake_device(serial: str = "d35df4cb4692", port: int = 5037):
    return types.SimpleNamespace(adb="/usr/local/bin/adb", serial=serial, server_port=port)


def test_is_adb_device_lost_error() -> None:
    assert _is_adb_device_lost_error("adb forward failed: error: device 'd35df4cb4692' not found")
    assert _is_adb_device_lost_error("adb forward failed: error: no devices/emulators found")
    assert _is_adb_device_lost_error("error: device offline")
    assert _is_adb_device_lost_error("cannot connect to daemon at tcp:5037")
    assert not _is_adb_device_lost_error("Connection refused")
    assert not _is_adb_device_lost_error("the game link closed the connection")


def test_adb_device_ready_parses_states(monkeypatch) -> None:
    dev = _fake_device()

    def _run_ok(cmd, **kw):
        return types.SimpleNamespace(stdout="List of devices attached\nd35df4cb4692\tdevice\n")

    monkeypatch.setattr(subprocess, "run", _run_ok)
    assert _adb_device_ready(dev) is True

    def _run_unauth(cmd, **kw):
        return types.SimpleNamespace(stdout="List of devices attached\nd35df4cb4692\tunauthorized\n")

    monkeypatch.setattr(subprocess, "run", _run_unauth)
    assert _adb_device_ready(dev) is False

    def _run_empty(cmd, **kw):
        return types.SimpleNamespace(stdout="List of devices attached\n\n")

    monkeypatch.setattr(subprocess, "run", _run_empty)
    assert _adb_device_ready(dev) is False


def test_restart_adb_server_calls_kill_then_start(monkeypatch) -> None:
    calls: list[list[str]] = []

    def _fake_run(cmd, **kw):
        calls.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    _restart_adb_server(_fake_device(port=5037))
    assert calls == [
        ["/usr/local/bin/adb", "-P", "5037", "kill-server"],
        ["/usr/local/bin/adb", "-P", "5037", "start-server"],
    ]
