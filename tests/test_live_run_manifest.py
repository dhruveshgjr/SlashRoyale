"""Phase 2A P0-C: manifest + log capture.  Never launches a live process."""

from __future__ import annotations

import io
import json

from hog26.live_run_manifest import (
    RunConfig,
    build_manifest,
    default_run_paths,
    run_command,
    sha256_file,
    write_manifest,
)


def test_manifest_records_checkpoint_and_config(tmp_path):
    ck = tmp_path / "mini.pt"
    ck.write_bytes(b"checkpoint-bytes")
    cfg = RunConfig(checkpoint=str(ck), gate_bias=0.5, sample=True, anti_leak_ticks=40,
                    bridge_defense_ticks=0, hero_abilities=False, counter_efficiency=True)
    m = build_manifest(cfg, ["python", "-m", "hog26.play_live"])
    assert m["checkpoint"]["sha256"] == sha256_file(ck)
    assert m["checkpoint"]["exists"] is True
    assert m["git"]["commit"]  # repo HEAD recorded
    assert m["config"]["gate_bias"] == 0.5 and m["config"]["sample"] is True
    assert m["counter_efficiency_status"] == "requested_but_unsupported_by_current_bridge_api"
    out = write_manifest(tmp_path / "m.json", m)
    assert json.loads(out.read_text())["manifest_version"] == "live-run-manifest.v1"


def test_default_paths_are_unambiguous(tmp_path):
    mp, lp = default_run_paths(tmp_path, stamp="20261223T120000Z")
    assert mp.name == "manifest_20261223T120000Z.json"
    assert lp.name == "live_20261223T120000Z.log"
    assert mp.parent == lp.parent


class _FakeProc:
    def __init__(self, lines, code=0, raise_interrupt=False):
        self.stdout = io.StringIO("".join(lines))
        self._code = code
        self._raise = raise_interrupt
        self.terminated = False

    def wait(self, timeout=None):
        if self._raise:
            raise KeyboardInterrupt
        return self._code

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.terminated = True


def test_run_command_tees_output_and_propagates_exit_code(tmp_path):
    proc = _FakeProc(["line-one\n", "line-two\n"], code=7)
    code = run_command(["fake"], log_path=tmp_path / "out.log",
                       popen_factory=lambda *a, **k: proc)
    assert code == 7
    assert (tmp_path / "out.log").read_text() == "line-one\nline-two\n"


def test_run_command_ctrl_c_terminates_child_and_returns_130(tmp_path):
    proc = _FakeProc(["start\n"], raise_interrupt=True)
    # KeyboardInterrupt raised from wait() after stdout is drained.
    code = run_command(["fake"], log_path=tmp_path / "out.log",
                       popen_factory=lambda *a, **k: proc)
    assert code == 130
    assert proc.terminated is True
