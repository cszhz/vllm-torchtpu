# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serial score-tile rows of the packed FP8 indexer: no padding when avoidable."""

import pytest

from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.dense_logits import (
    PACKED_FP8_MQA_CONFIG,
)
from vllm_torchtpu.models.vllm.deepseek_v41.v2.indexer_fp8 import (
    _decode_score_rows,
)
from vllm_torchtpu.models.vllm.deepseek_v41.v2.indexer_select import (
    _INDEX_UNTILED_SCORE_ELEMENTS,
)

QUERY_TILE = PACKED_FP8_MQA_CONFIG.query_tile  # one request's six decode queries


def _limit(capacity):
    return max(QUERY_TILE, _INDEX_UNTILED_SCORE_ELEMENTS // capacity)


@pytest.mark.parametrize(
    ("tokens", "capacity", "rows"),
    [
        # DP16 decode: 64 requests x 6 queries at 512k used to pad 384 rows to
        # 2 x 256 and fall back to the serial path; 32 requests at 1M padded
        # 192 rows to 2 x 128.
        (384, 524288, 192),
        (192, 1048576, 96),
        (1440, 131072, 720),
        # Batches that fit one tile, or that the limit already divides, keep it.
        (96, 1048576, 96),
        (384, 262144, 384),
        (384, 1048576, 128),
        (2048, 524288, 256),
    ],
)
def test_rows_tile_the_batch_without_padding(tokens, capacity, rows):
    assert _decode_score_rows(tokens, QUERY_TILE, _limit(capacity)) == rows


def test_rows_fall_back_to_the_limit_without_a_tile_divisor():
    # 1000 rows: no multiple of 6 divides them, so keep the budget-limited rows.
    assert _decode_score_rows(1000, QUERY_TILE, 256) == 256


@pytest.mark.parametrize("tokens", range(1, 4097, 7))
@pytest.mark.parametrize("capacity", [98944, 131072, 262144, 524288, 1048576])
def test_rows_stay_within_the_budget_and_never_pad_more(tokens, capacity):
    limit = _limit(capacity)
    rows = _decode_score_rows(tokens, QUERY_TILE, limit)
    old = min(max(tokens, QUERY_TILE), limit)
    padded = lambda r: -(-tokens // r) * r  # noqa: E731
    assert rows <= max(tokens, QUERY_TILE) and rows <= limit
    assert padded(rows) <= padded(old)
    if padded(old) == tokens:  # the old choice does not pad: unchanged
        assert rows == old
