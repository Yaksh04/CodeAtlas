from __future__ import annotations

import pytest

from codeatlas.retrieve.fusion import reciprocal_rank_fusion


def test_scores_match_the_formula() -> None:
    fused = dict(reciprocal_rank_fusion({"a": ["x", "y"], "b": ["y", "z"]}, k=60))
    assert fused["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["x"] == pytest.approx(1 / 61)
    assert fused["z"] == pytest.approx(1 / 62)


def test_agreement_beats_a_single_top_rank() -> None:
    fused = reciprocal_rank_fusion({"a": ["solo", "both"], "b": ["other", "both"]})
    assert fused[0][0] == "both"


def test_tie_goes_to_the_earlier_listed_source() -> None:
    # "zzz" and "aaa" are each rank 1 in one list: same score. Source order decides, not the id.
    assert [d for d, _ in reciprocal_rank_fusion({"a": ["zzz"], "b": ["aaa"]})] == ["zzz", "aaa"]
    assert [d for d, _ in reciprocal_rank_fusion({"b": ["aaa"], "a": ["zzz"]})] == ["aaa", "zzz"]


def test_mirrored_ranks_tie_break_on_first_source() -> None:
    fused = reciprocal_rank_fusion({"a": ["p", "q"], "b": ["q", "p"]})
    assert fused[0][1] == fused[1][1]
    assert [d for d, _ in fused] == ["p", "q"]


def test_duplicates_count_once_at_their_best_rank() -> None:
    assert reciprocal_rank_fusion({"a": ["x", "x"]}, k=0) == [("x", 1.0)]


def test_empty_inputs_and_bad_k() -> None:
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"a": []}) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"a": ["x"]}, k=-1)
