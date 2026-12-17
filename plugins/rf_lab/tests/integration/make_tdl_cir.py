#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Write a benchmark scene for the channel emulator from the 3GPP TR 38.901 TDL models.

The loop has three segments of growing delay spread: TDL-A 30 ns, TDL-B 100 ns
and TDL-C 300 ns. Every tap fades (Rayleigh, slowly), the channel is constant
within a slot, and no noise is added: over the air, the SNR is set by the
uplink power control. The tap tables come from Sionna.

This is the scene the shipped estimators were compared on over the air. It is
a channel model, not a ray-traced scene: use an export of the SionnaRT GUI to
evaluate a specific environment.

    python make_tdl_cir.py <output folder> [--slots 20000]   # slots per segment; 20000 give a 30 s loop
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import sionna

MODELS = Path(os.path.dirname(sionna.__file__)) / "phy/channel/tr38901/models"
SCENE = [("A", 30e-9), ("B", 100e-9), ("C", 300e-9)]  # (TDL model, delay spread in s) per segment
SAMPLE_RATE = 1536 * 30e3                              # 106 PRBs at 30 kHz subcarrier spacing
NUM_TAPS = 16


def profile(model, delay_spread):
    """Taps on the sample grid: delays in samples and mean powers of the NUM_TAPS strongest."""
    table = json.loads((MODELS / f"TDL-{model}.json").read_text())
    delays = np.round(np.array(table["delays"]) * delay_spread * SAMPLE_RATE).astype(int)
    powers = 10 ** (np.array(table["powers"]) / 10)
    grid = np.unique(delays)
    merged = np.array([powers[delays == delay].sum() for delay in grid])
    keep = np.sort(np.argsort(merged)[::-1][:NUM_TAPS])
    return grid[keep], merged[keep] / merged[keep].sum()


def fading(num_slots, num_taps, turns, rng, sinusoids=16):
    """Rayleigh fading per tap as a sum of sinusoids that completes whole turns per segment."""
    time = np.arange(num_slots) / num_slots
    frequency = rng.integers(-turns, turns + 1, size=(num_taps, sinusoids))
    phase = rng.uniform(0, 2 * np.pi, size=(num_taps, sinusoids))
    return np.exp(1j * (2 * np.pi * frequency[None] * time[:, None, None] + phase[None])).sum(-1) / np.sqrt(sinusoids)


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("folder", type=Path)
parser.add_argument("--slots", type=int, default=20000, help="slots per segment")
args = parser.parse_args()

rng = np.random.default_rng(7)
# One packed entry per OFDM symbol: norm, taps as (re, im), tap delays; see the channel emulation tutorial.
entry = np.dtype([("norm", "<f4"), ("taps", "<f4", (NUM_TAPS, 2)), ("delays", "<u2", NUM_TAPS)])
segments = []
for model, delay_spread in SCENE:
    delays, powers = profile(model, delay_spread)
    taps = fading(args.slots, len(delays), max(2, args.slots // 2000), rng) * np.sqrt(powers)
    taps /= np.linalg.norm(taps, axis=1, keepdims=True)  # the emulator expects normalized taps
    cirs = np.zeros(args.slots, dtype=entry)
    cirs["norm"] = 1.0
    cirs["taps"][:, : len(delays), 0] = taps.real
    cirs["taps"][:, : len(delays), 1] = taps.imag
    cirs["delays"][:, : len(delays)] = delays
    segments.append(np.repeat(cirs, 14))                 # the same CIR for all 14 symbols of a slot
    print(f"TDL-{model} {delay_spread * 1e9:.0f} ns: {len(delays)} taps, longest delay {delays.max()} samples")

cirs = np.concatenate(segments)
args.folder.mkdir(parents=True, exist_ok=True)
cirs.tofile(args.folder / "cirs.bin")
config = {"num_taps": NUM_TAPS, "num_cirs": len(cirs), "sigma_scaling": 0.0, "sigma_max": 0.0}
(args.folder / "config.json").write_text(json.dumps({"channel_emulation": config}, indent=4))
print(f"{len(cirs)} CIRs in {args.folder}")
