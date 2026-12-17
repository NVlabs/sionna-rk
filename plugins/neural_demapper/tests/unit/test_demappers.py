#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

import pytest

import numpy as np

@pytest.fixture
def configured_trt_dm(compiled_modules):
    trt_dm = compiled_modules["trt_demapper"]
    import os
    # path to models relative to this test file
    # __file__ is .../tests/unit/test_demappers.py
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Always use base filename - the C++ runtime will apply PLAN_POSTFIX if set
    model_file = "neural_demapper.2xfloat16.plan"
    model_path = os.path.join(base_dir, "models", model_file)
    
    # Check if the actual file exists (C++ will apply postfix at runtime)
    # For validation, check if the expected file with postfix exists if PLAN_POSTFIX is set
    plan_postfix = os.getenv("PLAN_POSTFIX", "")
    if plan_postfix:
        # Check that the postfixed file exists
        postfixed_path = os.path.join(base_dir, "models", f"neural_demapper.2xfloat16{plan_postfix}.plan")
        if not os.path.exists(postfixed_path):
            pytest.fail(f"Requested host model file not found: {postfixed_path}")
    else:
        # Check that the base file exists
        if not os.path.exists(model_path):
            pytest.skip(f"Model file not found: {model_path}")

    trt_dm.configure(model_path, 1) # 1 for normalized inputs
    return trt_dm

NUM_BITS_PER_SYMBOL = 4
QAM_THRESHOLD_MAG = 2 * 0.3162278

use_sionna_reference = True

if use_sionna_reference:
    import sionna as sn
    import torch

    # Generate the reference data on the CPU. Only the *reference* LLRs are
    # produced with Sionna here; the TRT demapper under test runs on the GPU via
    # its own C++/TensorRT runtime. Forcing Sionna to the CPU keeps this path
    # portable and deterministic, and avoids torch CUDA RNG failures on bleeding
    # edge GPUs (e.g. AGX Thor, where torch.randint on CUDA raises
    # "CUDA error: invalid argument").
    sn.phy.config.device = "cpu"

    mapper = sn.phy.mapping.Mapper("qam", NUM_BITS_PER_SYMBOL)
    demapper = sn.phy.mapping.Demapper("app", "qam", NUM_BITS_PER_SYMBOL)

    EBN0_DB = 17.0 # Eb/N0 in dB
    binary_source = sn.phy.mapping.BinarySource()
    awgn_channel = sn.phy.channel.AWGN()
    no = sn.phy.utils.ebnodb2no(ebno_db=EBN0_DB,
                                num_bits_per_symbol=NUM_BITS_PER_SYMBOL,
                                coderate=1.0)
    # Fixed noise variance corresponding to EBN0_DB. Using a realistic, constant
    # Eb/N0 (instead of a random per-symbol value) keeps symbols unambiguous so
    # the TRT vs. reference comparison is meaningful and not dominated by
    # near-zero-LLR (undecidable) bits.
    NO_EBNO = torch.tensor(float(no), dtype=torch.float32)


# Seed all RNGs so the test data is deterministic. Combined with the fixed
# noise level above, this makes the accuracy assertions reproducible rather
# than flaky (tiny sample sizes leave no margin under the 0.98 threshold).
# Sionna PHY uses its own internal RNGs (numpy/torch/python) that are NOT
# controlled by torch.manual_seed; they must be reset via sn.phy.config.seed.
SEED = 0xC0FFEE

@pytest.fixture(autouse=True)
def _seed_rng():
    np.random.seed(SEED)
    if use_sionna_reference:
        # torch.manual_seed is belt-and-suspenders: sn.phy.config.seed already
        # resets the relevant torch RNGs, but seeding torch's global PRNG too
        # makes the intent explicit and covers any torch.randn usage that does
        # not go through Sionna's per-device generators.
        torch.manual_seed(SEED)
        sn.phy.config.seed = SEED

def generate_symbols(num_symbols):
    magnitudes_i = np.random.randint(1, 32767, size=(num_symbols, 2), dtype=np.int16)
    magnitudes_h = np.ldexp(magnitudes_i.astype(np.float32), -8).astype(np.float16)

    if use_sionna_reference:
        no = NO_EBNO
        bits = binary_source([num_symbols, NUM_BITS_PER_SYMBOL])
        x = mapper(bits)
        symbols_cx = awgn_channel(x, no).detach().cpu().numpy()
        symbols_h = np.concatenate((np.real(symbols_cx), np.imag(symbols_cx)), axis=-1).astype(np.float16)
    else:
        bits = None
        symbols_h = np.random.uniform(-1.1, 1.1, size=magnitudes_i.shape).astype(np.float16)
        no = 0.4

    symbols_i = (symbols_h.astype(np.float32) * magnitudes_i / QAM_THRESHOLD_MAG).clip(min=-32768, max=32767).astype(np.int16)
    symbols_h = np.ldexp(symbols_i.astype(np.float32), -8).astype(np.float16)

    if use_sionna_reference:
        t_symbols = torch.tensor(symbols_h, dtype=torch.float32)
        t_magnitudes = torch.tensor(magnitudes_h, dtype=torch.float32)
        t_no = torch.tensor(no.numpy() if isinstance(no, torch.Tensor) else no, dtype=torch.float32)
        t_symbols = t_symbols / t_magnitudes * QAM_THRESHOLD_MAG
        llrs_ref = demapper(torch.complex(t_symbols[...,0:1],
                                          t_symbols[...,1:2]),
                            t_no)
        llrs_ref = -llrs_ref.detach().cpu().numpy()
    else:
        llrs_ref = None

    return symbols_i, magnitudes_i, bits, llrs_ref


@pytest.mark.parametrize("num_symbols", [(512), (32), (24), (2), (1)])
def test_trt_demapper_running(configured_trt_dm, num_symbols):
    symbols_i, magnitudes_i, _, _ = generate_symbols(num_symbols)

    symbols_h = np.ldexp(symbols_i.astype(np.float32), -8).astype(np.float16)
    magnitudes_h = np.ldexp(magnitudes_i.astype(np.float32), -8).astype(np.float16)

    unnormalized_symbols_h = np.concatenate((symbols_h, magnitudes_h), axis=-1)
    normalized_symbols_h = symbols_h / magnitudes_h

    llrs_h = configured_trt_dm.run_qam(normalized_symbols_h, NUM_BITS_PER_SYMBOL)

    assert np.any(llrs_h != 0)

@pytest.mark.parametrize("num_symbols", [(1024), (32), (24), (2), (1)])
def test_trt_decode(configured_trt_dm, num_symbols):
    symbols_i, magnitudes_i, bits, llrs_ref = generate_symbols(num_symbols)

    llrs_i = configured_trt_dm.decode_qam(symbols_i, magnitudes_i, NUM_BITS_PER_SYMBOL)
    assert np.any(llrs_i != 0)

    llrs_h = np.ldexp(llrs_i.astype(np.float32), -8).astype(np.float16)

    if bits is not None:
        if isinstance(bits, torch.Tensor):
            bits = bits.detach().cpu().numpy()
        bit_signs = 1 - 2 * bits
        correct_mask = bit_signs == np.sign(llrs_h)

        assert np.count_nonzero(correct_mask) / llrs_h.size >= 0.5

    if llrs_ref is not None:
        decision_threshold = 0.66
        llrs_ref = (llrs_ref / decision_threshold).clip(-1, 1)
        llrs_h = (llrs_h / decision_threshold).clip(-1, 1)

        assert np.count_nonzero(np.abs(llrs_h - llrs_ref) < 1.0) / llrs_h.size >= 0.98
