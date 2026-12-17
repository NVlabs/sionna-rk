#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

import pytest
import numpy as np
import os

@pytest.fixture
def trt_receiver_module(compiled_modules):
    """Get the TRT receiver module from compiled modules."""
    return compiled_modules["trt_receiver"]


@pytest.mark.parametrize("num_prbs", [(24)])
def test_trt_receiver_running(trt_receiver_module, num_prbs, batch_size=1, num_tx=1, num_antennas=1, num_ofdm_symbols=13, num_subcarriers_per_prb=12, num_pilots_per_prb=18, num_dmrs_symbols=3):
    """Test that the TRT receiver runs without crashing and produces non-zero output."""
    trt_nr = trt_receiver_module

    symbols_i = np.random.randint(-32768, 32767, size=(batch_size, num_prbs * num_subcarriers_per_prb, num_ofdm_symbols, num_antennas, 2), dtype=np.int16)
    h_i = np.random.randint(-32768, 32767, size=(batch_size, num_prbs * num_pilots_per_prb, num_tx, num_antennas, 2), dtype=np.int16)
    dmrs_port_mask_i = np.ones((batch_size, num_tx), dtype=np.int16)
    dmrs_ofdm_pos = np.array([[2, 7, 11]], dtype=np.int32)  # Typical DMRS positions for additional_position=2
    dmrs_subcarrier_pos = np.array([[0, 2, 4, 6, 8, 10]], dtype=np.int32)  # Typical subcarrier positions

    symbols_h = np.ldexp(symbols_i.astype(np.float32), -8).astype(np.float16)
    h_h = np.ldexp(h_i.astype(np.float32), -8).astype(np.float16)
    dmrs_port_mask_h = np.ldexp(dmrs_port_mask_i.astype(np.float32), -8).astype(np.float16)

    real, imag = (np.ascontiguousarray(symbols_h[..., i]) for i in range(2))
    h_real, h_imag = (np.ascontiguousarray(h_h[..., i]) for i in range(2))
    llrs_h = trt_nr.run_nrx(real, imag, h_real, h_imag, dmrs_port_mask_h, dmrs_ofdm_pos, dmrs_subcarrier_pos, 4)

    expected_shape = (
        batch_size,
        4,
        num_tx,
        num_prbs * num_subcarriers_per_prb,
        num_ofdm_symbols,
    )
    assert llrs_h.shape == expected_shape
    assert llrs_h.dtype == np.float16
    assert np.all(np.isfinite(llrs_h))
    assert np.any(llrs_h != 0), "TRT receiver output should contain non-zero values"


@pytest.mark.parametrize("num_prbs", [(24)])
def test_trt_decode(trt_receiver_module, num_prbs, batch_size=1, num_tx=1, num_antennas=1, num_ofdm_symbols=13, num_subcarriers_per_prb=12, num_pilots_per_prb=18, num_bits_per_symbol=4):
    """Test the decode function with random inputs."""
    trt_nr = trt_receiver_module

    symbols_i = np.random.randint(-32768, 32767, size=(batch_size, num_prbs * num_subcarriers_per_prb, num_ofdm_symbols, num_antennas, 2), dtype=np.int16)
    h_i = np.random.randint(-32768, 32767, size=(batch_size, num_prbs * num_pilots_per_prb, num_tx, num_antennas, 2), dtype=np.int16)
    dmrs_port_mask_i = np.ones((batch_size, num_tx), dtype=np.int16)
    dmrs_ofdm_pos = np.array([[2, 7, 11]], dtype=np.int32)
    prb_pilot_pos = np.array([[0, 2, 4, 6, 8, 10]], dtype=np.int32)
    scaling_factor = 10.0

    llrs_i = trt_nr.decode(symbols_i, h_i, 1/scaling_factor, dmrs_port_mask_i, dmrs_ofdm_pos, prb_pilot_pos, num_bits_per_symbol)

    expected_shape = (
        batch_size,
        num_tx * num_prbs * num_subcarriers_per_prb,
        num_ofdm_symbols,
        num_bits_per_symbol,
    )
    assert llrs_i.shape == expected_shape
    assert llrs_i.dtype == np.int16
    assert np.any(llrs_i != 0), "decode() output should contain non-zero values"


def test_trt_decode_blocks(trt_receiver_module, num_ofdm_symbols=13, num_dmrs_symbols=3, num_bits_per_symbol=4):
    """Wide allocations are decoded as independent 24-PRB blocks."""
    trt_nr = trt_receiver_module
    block_subcarriers = 24 * 12
    num_subcarriers = 2 * block_subcarriers

    symbols_i = np.random.randint(-32768, 32767, size=(1, num_subcarriers, num_ofdm_symbols, 1, 2), dtype=np.int16)
    # OAI provides one row of channel estimates per DMRS symbol
    h_rows = np.random.randint(-32768, 32767, size=(num_dmrs_symbols, num_subcarriers // 2, 2), dtype=np.int16)
    port_mask = np.ones((1, 1), dtype=np.int16)
    dmrs_ofdm_pos = np.array([[2, 7, 11]], dtype=np.int32)
    prb_pilot_pos = np.array([[0, 2, 4, 6, 8, 10]], dtype=np.int32)

    def decode(symbols, rows):
        h = np.ascontiguousarray(rows.reshape(1, -1, 1, 1, 2))
        return trt_nr.decode(np.ascontiguousarray(symbols), h, 0.1, port_mask, dmrs_ofdm_pos, prb_pilot_pos, num_bits_per_symbol)

    llrs = decode(symbols_i, h_rows)
    half = block_subcarriers // 2
    blocks = [decode(symbols_i[:, b * block_subcarriers:(b + 1) * block_subcarriers], h_rows[:, b * half:(b + 1) * half])
              for b in range(2)]

    # batched and single-block inference may use different TRT kernels
    np.testing.assert_allclose(llrs, np.concatenate(blocks, axis=1), atol=1)
