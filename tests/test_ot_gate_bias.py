from __future__ import annotations

import json
import types

from hog26.firstlight_bridge import FirstLightBridge


def _make_stub_bridge(gate_bias: float = 0.50, ot_gate_bias: float | None = 0.30) -> FirstLightBridge:
    bridge = object.__new__(FirstLightBridge)
    bridge.gate_bias = float(gate_bias)
    bridge.ot_gate_bias = float(ot_gate_bias) if ot_gate_bias is not None else None
    bridge.sample = False
    bridge._enhanced_server = bool(
        bridge.gate_bias or bridge.ot_gate_bias is not None or bridge.sample
    )
    bridge._proc = None
    return bridge


class _FakePipe:
    def __init__(self, response: dict) -> None:
        self.written: list[str] = []
        self._response = json.dumps(response) + "\n"

    def write(self, data: str) -> None:
        self.written.append(data)

    def flush(self) -> None:
        pass

    def readline(self) -> str:
        return self._response


def _attach_fake_proc(bridge: FirstLightBridge, response: dict | None = None) -> _FakePipe:
    pipe = _FakePipe(response or {"ok": True})
    bridge._launch = lambda: None  # type: ignore[method-assign]
    bridge._proc = types.SimpleNamespace(stdin=pipe, stdout=pipe)
    return pipe


def test_active_gate_bias_regulation_vs_overtime() -> None:
    bridge = _make_stub_bridge(gate_bias=0.50, ot_gate_bias=0.30)
    assert bridge.active_gate_bias(types.SimpleNamespace(tick=0, overtime=False)) == 0.50
    assert bridge.active_gate_bias(types.SimpleNamespace(tick=2000, overtime=False)) == 0.50
    assert bridge.active_gate_bias(types.SimpleNamespace(tick=3599, overtime=False)) == 0.50
    assert bridge.active_gate_bias(types.SimpleNamespace(tick=3600, overtime=False)) == 0.30
    assert bridge.active_gate_bias(types.SimpleNamespace(tick=4200, overtime=False)) == 0.30
    assert bridge.active_gate_bias(types.SimpleNamespace(tick=3500, overtime=True)) == 0.30


def test_active_gate_bias_disabled_when_none() -> None:
    bridge = _make_stub_bridge(gate_bias=0.50, ot_gate_bias=None)
    assert bridge.active_gate_bias(types.SimpleNamespace(tick=2000, overtime=False)) == 0.50
    assert bridge.active_gate_bias(types.SimpleNamespace(tick=3600, overtime=False)) == 0.50
    assert bridge.active_gate_bias(types.SimpleNamespace(tick=3500, overtime=True)) == 0.50


def test_active_gate_bias_supports_zero_ot_bias() -> None:
    bridge = _make_stub_bridge(gate_bias=0.50, ot_gate_bias=0.0)
    assert bridge.active_gate_bias(types.SimpleNamespace(tick=2000, overtime=False)) == 0.50
    assert bridge.active_gate_bias(types.SimpleNamespace(tick=3600, overtime=False)) == 0.0
    assert bridge.active_gate_bias(types.SimpleNamespace(tick=3500, overtime=True)) == 0.0


def test_request_preserves_explicit_ot_gate_bias() -> None:
    bridge = _make_stub_bridge(gate_bias=0.50, ot_gate_bias=0.30)
    pipe = _attach_fake_proc(bridge)
    resp = bridge._request({"op": "act", "observation": {"dummy": 1}, "gate_bias": 0.30})
    assert resp == {"ok": True}
    sent = json.loads(pipe.written[0])
    assert sent["gate_bias"] == 0.30

    pipe2 = _attach_fake_proc(bridge)
    bridge._request({"op": "act", "observation": {"dummy": 1}, "gate_bias": 0.0})
    assert json.loads(pipe2.written[0])["gate_bias"] == 0.0

    pipe3 = _attach_fake_proc(bridge)
    bridge._request({"op": "act", "observation": {"dummy": 1}})
    assert json.loads(pipe3.written[0])["gate_bias"] == 0.50
