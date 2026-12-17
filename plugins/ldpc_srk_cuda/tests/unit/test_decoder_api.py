#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
import numpy as np
import pytest


def test_decoder_returns_only_requested_output_bytes(compiled_decoder):
    llrs = np.zeros(68 * 2, dtype=np.int8)

    decoded = compiled_decoder.decode(1, 2, llrs, 44, 1)

    assert decoded.shape == (6,)


def test_decoder_rejects_zero_iterations(compiled_decoder):
    llrs = np.zeros(68 * 2, dtype=np.int8)

    with pytest.raises(ValueError, match="num_iter"):
        compiled_decoder.decode(1, 2, llrs, 44, 0)


def test_decoder_rejects_incorrect_llr_length(compiled_decoder):
    llrs = np.zeros(68 * 2 - 1, dtype=np.int8)

    with pytest.raises(ValueError, match="LLR"):
        compiled_decoder.decode(1, 2, llrs, 44, 1)


@pytest.mark.parametrize(
    ("bg", "z", "block_length", "message"),
    [
        (3, 2, 44, "BG"),
        (1, 1, 44, "lifting factor"),
        (1, 2, 0, "block_length"),
        (1, 2, 137, "block_length"),
    ],
)
def test_decoder_rejects_invalid_parameters(
    compiled_decoder, bg, z, block_length, message
):
    llrs = np.zeros(68 * 2, dtype=np.int8)

    with pytest.raises(ValueError, match=message):
        compiled_decoder.decode(bg, z, llrs, block_length, 1)
