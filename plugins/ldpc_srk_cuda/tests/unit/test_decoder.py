#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
import pytest
import numpy as np
import torch
import sionna as sn
from sionna.phy.fec.ldpc import LDPC5GEncoder

def to_decoder_input(enc, llr):
    """
    Adapts Sionna/Input LLRs to the format expected by the CUDA kernel.
    Returns the base graph, the lifting factor and int8 LLRs of shape [bs, num_vn].
    """
    if isinstance(llr, torch.Tensor):
        llr_np = llr.detach().cpu().numpy()
    else:
        llr_np = np.asarray(llr)

    bs = llr_np.shape[0]
    Zc = enc.z
    k = enc.k
    n = enc.n
    BG = 1 if enc._bg == "bg1" else 2

    num_vn = 68*Zc if BG == 1 else 52*Zc
    parity_start = 22*Zc if BG == 1 else 10*Zc

    llr_ch = np.clip(llr_np/32*127, -127, 127).astype(np.int8)

    llr_input = np.zeros((bs, num_vn), dtype=np.int8)

    # 2*Zc are punctured columns in 5G LDPC
    llr_input[:, 2*Zc:k] = llr_ch[:, :k-2*Zc]

    # Shortened bits are set to max LLR (certainty)
    llr_input[:, k:parity_start] = 127

    llr_input[:, parity_start:parity_start+n-k+2*Zc] = llr_ch[:, k-2*Zc:]

    return BG, Zc, llr_input

def decode_cuda(compiled_decoder, enc, llr, num_iter):
    """
    Wrapper to call the CUDA decoder, one codeword at a time.
    """
    BG, Zc, llr_input = to_decoder_input(enc, llr)
    bs = llr_input.shape[0]
    k = enc.k

    uhats = np.zeros((bs, k), dtype=np.uint8)

    for i in range(bs):
        u_packed = compiled_decoder.decode(BG, Zc, llr_input[i], k, num_iter)

        unpacked = np.unpackbits(u_packed.view(np.uint8))

        uhats[i] = unpacked[:k]

    return uhats

def noisy_llrs(enc, bs, noise_std, seed):
    """LLRs of `bs` random codewords after BPSK and Gaussian noise."""
    torch.manual_seed(seed)
    u = torch.randint(0, 2, (bs, enc.k), dtype=torch.float32)
    x = 1.0 - 2.0 * enc(u)
    y = x + noise_std * torch.randn_like(x)
    return u.numpy().astype(np.uint8), 2.0 * y / noise_std**2

# Representative configurations covering lifting sets iLS 2, 4, 6, and 7.
# BG selection per 3GPP 38.212: BG2 if k<=292 OR (k<=3824 AND rate<=0.67) OR rate<=0.25
TEST_CONFIGS = [
    # BG1 configs - different lifting sets (rate > 0.67 for k > 292)
    ("bg1", 440, 550),    # Z=20, iLS=2, rate=0.8
    ("bg1", 660, 825),    # Z=30, iLS=7, rate=0.8
    ("bg1", 800, 1000),   # Z=40, iLS=2, rate=0.8
    # BG2 configs - different lifting sets (k<=292 OR rate<=0.67)
    ("bg2", 292, 584),    # Z=40, iLS=2, rate=0.5
    ("bg2", 200, 400),    # Z=26, iLS=6, rate=0.5
    ("bg2", 100, 200),    # Z=18, iLS=4, rate=0.5
]

@pytest.mark.parametrize("bg,k,n", TEST_CONFIGS)
def test_decoder_identity(compiled_decoder, bg, k, n):
    """
    Test that the decoder works with high SNR (effectively clean channel).
    Tests multiple (k, n) configurations to exercise different lifting factors.
    """
    encoder = LDPC5GEncoder(k, n)

    expected_bg = "bg1" if bg == "bg1" else "bg2"
    assert encoder._bg == expected_bg, f"Expected {expected_bg} but got {encoder._bg}"

    bs = 10
    u = torch.randint(0, 2, (bs, k), dtype=torch.float32)

    c = encoder(u)

    # BPSK: 0 -> +1, 1 -> -1
    x = 1.0 - 2.0 * c

    y = x

    llr_sim = y * 30.0

    llr_t = llr_sim if isinstance(llr_sim, torch.Tensor) else torch.tensor(llr_sim, dtype=torch.float32)

    num_iter = 50

    print(f"Testing: BG={1 if encoder._bg == 'bg1' else 2}, Z={encoder.z}, k={k}, n={n}")

    u_hat = decode_cuda(compiled_decoder, encoder, llr_t, num_iter)

    u_int = u.numpy().astype(np.uint8)

    start_sys = 2 * encoder.z
    sys_errors = np.sum(u_int[:, start_sys:k] != u_hat[:, start_sys:k])

    print(f"Systematic Bit Errors: {sys_errors}/{bs * (k - start_sys)}")

    if sys_errors > 0:
        print(f"Found {sys_errors} systematic bit errors")

    total_errors = np.sum(u_int != u_hat)
    print(f"Total Bit Errors: {total_errors}/{bs * k}")

    assert sys_errors == 0, f"Found {sys_errors} systematic bit errors in clean channel test for {bg} (k={k}, n={n}, Z={encoder.z}) - expected 0"
    assert total_errors == 0, f"Found {total_errors} total bit errors in clean channel test for {bg} (k={k}, n={n}, Z={encoder.z}) - expected 0"

def test_decoder_reinitializes_after_shutdown(compiled_decoder):
    encoder = LDPC5GEncoder(440, 550)
    u = torch.zeros((1, encoder.k), dtype=torch.float32)
    c = encoder(u)
    llr = (1.0 - 2.0 * c) * 30.0

    first = decode_cuda(compiled_decoder, encoder, llr, num_iter=8)
    compiled_decoder.shutdown()
    second = decode_cuda(compiled_decoder, encoder, llr, num_iter=8)
    compiled_decoder.shutdown()

    np.testing.assert_array_equal(first, second)

def test_decoder_bler_perf(compiled_decoder):
    """
    Run a small MC simulation to check BLER is reasonable at a specific SNR point.
    Using parameters from the notebook.
    """
    k = 800
    n = 1000
    num_iter = 8
    torch.manual_seed(0)

    enc = LDPC5GEncoder(k, n)

    num_bits_per_symbol = 2 # QPSK

    constellation = sn.phy.mapping.Constellation("qam", num_bits_per_symbol)
    mapper = sn.phy.mapping.Mapper(constellation=constellation)
    demapper = sn.phy.mapping.Demapper("maxlog", constellation=constellation)
    awgn_channel = sn.phy.channel.AWGN()
    binary_source = sn.phy.mapping.BinarySource()

    ebno_db = 6.0
    coderate = k/n
    no = sn.phy.utils.ebnodb2no(ebno_db, num_bits_per_symbol=num_bits_per_symbol, coderate=coderate)

    bs = 100
    u = binary_source([bs, k])
    c = enc(u)
    x = mapper(c)
    y = awgn_channel(x, no)
    llr = demapper(y, no)

    # Sionna 2 LLR convention: positive LLR indicates bit is likely 1
    # 5G LDPC expects LLR = log(P(0)/P(1)), so invert
    llr = -llr

    u_hat = decode_cuda(compiled_decoder, enc, llr, num_iter)

    bler = sn.phy.utils.compute_bler(u, torch.tensor(u_hat, dtype=u.dtype, device=u.device))

    assert bler <= .1, f"BLER {bler} at 6dB"


# The batch is larger than the decoder's internal batch size, so that it is split.
@pytest.mark.parametrize("bg,k,n", [("bg1", 800, 1000), ("bg2", 200, 400)])
def test_batch_decode_equals_one_decode_per_codeword(compiled_decoder, bg, k, n):
    enc = LDPC5GEncoder(k, n)
    assert enc._bg == bg
    bs, num_iter = 40, 8
    # noisy enough that some codewords fail: the comparison then also covers wrong decisions
    u, llr = noisy_llrs(enc, bs, noise_std=0.54 if bg == "bg1" else 0.8, seed=1)
    BG, Zc, llr_input = to_decoder_input(enc, llr)

    single = np.stack([compiled_decoder.decode(BG, Zc, llr_input[i], k, num_iter) for i in range(bs)])
    batch = compiled_decoder.decode_batch(BG, Zc, llr_input, k, num_iter)

    assert batch.shape == (bs, (k + 7) // 8) and batch.dtype == np.uint8
    np.testing.assert_array_equal(batch, single)
    decoded = np.unpackbits(batch, axis=1)[:, :k]
    correct = np.all(decoded == u, axis=1)
    assert 0 < correct.sum() < bs, "the test should contain both decoded and failed codewords"


def test_batch_decode_of_one_codeword(compiled_decoder):
    enc = LDPC5GEncoder(440, 550)
    u, llr = noisy_llrs(enc, 1, noise_std=0.3, seed=2)
    BG, Zc, llr_input = to_decoder_input(enc, llr)
    batch = compiled_decoder.decode_batch(BG, Zc, llr_input, enc.k, 8)
    np.testing.assert_array_equal(np.unpackbits(batch, axis=1)[:, :enc.k], u)


def test_batch_decode_rejects_wrong_codeword_length(compiled_decoder):
    with pytest.raises(ValueError):
        compiled_decoder.decode_batch(1, 20, np.zeros((3, 68 * 20 - 1), dtype=np.int8), 440, 8)


@pytest.mark.parametrize("bg,k,n,noise_std", [("bg1", 800, 1000, 0.54), ("bg2", 200, 400, 0.8)])
def test_early_stop_does_not_change_the_decoded_bits(compiled_decoder, bg, k, n, noise_std):
    enc = LDPC5GEncoder(k, n)
    u, llr = noisy_llrs(enc, 40, noise_std, seed=1)
    BG, Zc, llr_input = to_decoder_input(enc, llr)

    fixed = compiled_decoder.decode_batch(BG, Zc, llr_input, k, 8, early_stop=False)
    early = compiled_decoder.decode_batch(BG, Zc, llr_input, k, 8, early_stop=True)

    correct = np.all(np.unpackbits(fixed, axis=1)[:, :k] == u, axis=1)
    assert 0 < correct.sum() < 40, "the test should contain both decoded and failed codewords"
    np.testing.assert_array_equal(early, fixed)


def test_early_stop_skips_the_work_for_decoded_codewords(compiled_decoder):
    import time
    enc = LDPC5GEncoder(8448, 12672)   # full-size codewords, where the node updates dominate
    u, llr = noisy_llrs(enc, 10, noise_std=0.05, seed=3)
    BG, Zc, llr_input = to_decoder_input(enc, llr)

    def median_ms(early_stop):
        times = []
        for _ in range(15):
            start = time.perf_counter()
            bits = compiled_decoder.decode_batch(BG, Zc, llr_input, enc.k, 200, early_stop=early_stop)
            times.append(time.perf_counter() - start)
        np.testing.assert_array_equal(np.unpackbits(bits, axis=1)[:, :enc.k], u)
        return 1e3 * np.median(times)

    fixed, early = median_ms(False), median_ms(True)
    assert early < fixed / 1.5, f"early stop {early:.2f} ms, fixed iterations {fixed:.2f} ms"


# At high code rates, most parity bits are not transmitted. The decoder then drops
# the corresponding rows of the base graph, which must not change the result.
@pytest.mark.parametrize("bg,k,n,noise_std", [("bg1", 800, 900, 0.46), ("bg2", 200, 260, 0.56), ("bg2", 800, 2400, 1.0)])
def test_dropping_unused_rows_does_not_change_the_decoded_bits(compiled_decoder, bg, k, n, noise_std):
    enc = LDPC5GEncoder(k, n)
    assert enc._bg == bg
    u, llr = noisy_llrs(enc, 40, noise_std, seed=1)
    BG, Zc, llr_input = to_decoder_input(enc, llr)

    for early_stop in (False, True):
        full = compiled_decoder.decode_batch(BG, Zc, llr_input, k, 8, early_stop=early_stop, full_graph=True)
        reduced = compiled_decoder.decode_batch(BG, Zc, llr_input, k, 8, early_stop=early_stop, full_graph=False)
        np.testing.assert_array_equal(reduced, full)

    correct = np.all(np.unpackbits(full, axis=1)[:, :k] == u, axis=1)
    assert 0 < correct.sum() < 40, f"the test should contain both decoded and failed codewords, got {correct.sum()}"


def test_dropping_unused_rows_is_faster_at_a_high_code_rate(compiled_decoder):
    import time
    enc = LDPC5GEncoder(8448, 9216)   # rate 0.92, as at the highest MCS
    u, llr = noisy_llrs(enc, 10, noise_std=0.2, seed=3)
    BG, Zc, llr_input = to_decoder_input(enc, llr)

    def median_ms(full_graph):
        times = []
        for _ in range(30):
            start = time.perf_counter()
            compiled_decoder.decode_batch(BG, Zc, llr_input, enc.k, 50, early_stop=False, full_graph=full_graph)
            times.append(time.perf_counter() - start)
        return 1e3 * np.median(times)

    full, reduced = median_ms(True), median_ms(False)
    assert reduced < full / 1.5, f"reduced graph {reduced:.2f} ms, full graph {full:.2f} ms"
