"""Phase 2B §4A: retarget_sequence helper (additive server mode support)."""

from types import SimpleNamespace

import torch

from hog26.fl_debug_server import biased_gate_probs, decode_plan, retarget_sequence


def _seq():
    return SimpleNamespace(
        gate=torch.tensor([1]),
        micro_action_count=torch.tensor([1]),
        candidate_index=torch.tensor([[7, -1]]),
        candidate_uid=torch.tensor([[42, -1]]),
        target_cell=torch.tensor([[171, -1]]),  # gy=9, gx=9 -> 9*18+9
        delay_offset_bin=torch.tensor([[0, -1]]),
    )


def test_retarget_replaces_cell_without_mutating_original():
    seq = _seq()
    out = retarget_sequence(seq, 5 * 18 + 9)
    assert int(out.target_cell[0, 0]) == 99
    assert int(seq.target_cell[0, 0]) == 171  # original untouched
    # All other fields preserved (record_action resolves candidate by UID).
    assert int(out.candidate_uid[0, 0]) == 42
    assert int(out.gate[0]) == 1
    assert int(out.micro_action_count[0]) == 1


def test_decode_plan_sample_takes_precedence_over_gate_bias():
    # Task 20D.5 regression: gate_bias branch used to shadow sample=True,
    # making the sample sim arm a silent no-op.
    assert decode_plan(0.5, True) == "sampled_biased"
    assert decode_plan(0.0, True) == "sampled"
    assert decode_plan(0.5, False) == "biased_argmax"
    assert decode_plan(0.0, False) == "argmax"


def test_biased_gate_probs_shift_act_mass():
    base = biased_gate_probs([0.0, 0.0], 0.0)
    assert base == [0.5, 0.5]
    biased = biased_gate_probs([0.0, 0.0], 1.0)
    assert biased[1] > 0.7 and abs(sum(biased) - 1.0) < 1e-9
    neg = biased_gate_probs([0.0, 0.0], -1.0)
    assert neg[0] > 0.7
