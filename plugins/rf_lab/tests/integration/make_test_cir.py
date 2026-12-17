#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Write a short multipath CIR loop for testing the hot-swap without the SionnaRT GUI.

Four taps with fixed delays whose phases rotate at different rates; every
rotation completes whole turns per loop, so the loop is seamless. This is a
test channel, not a scene: use an export of the SionnaRT GUI for real results.

    python make_test_cir.py <output folder> [--slots 16000] [--sigma 30]
"""
import argparse
import json
from pathlib import Path

import numpy as np

DELAYS = np.array([0, 4, 9, 15], dtype=np.uint16)   # in samples
GAINS = np.array([1.0, 0.7, 0.5, 0.35])
TURNS = np.array([0, 3, -7, 11])                    # phase turns of each tap per loop

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("folder", type=Path)
parser.add_argument("--slots", type=int, default=16000)
parser.add_argument("--sigma", type=float, default=30.0, help="noise standard deviation in sample units")
args = parser.parse_args()

num_cirs = 14 * args.slots
phase = 2 * np.pi * np.outer(np.arange(num_cirs) / num_cirs, TURNS)
taps = GAINS * np.exp(1j * phase)                    # (symbol, tap)

# One packed entry per OFDM symbol: norm, taps as (re, im), tap delays; see the channel emulation tutorial.
entry = np.dtype([("norm", "<f4"), ("taps", "<f4", (len(DELAYS), 2)), ("delays", "<u2", len(DELAYS))])
assert entry.itemsize % 4 == 0
cirs = np.zeros(num_cirs, dtype=entry)
norm = np.linalg.norm(taps, axis=1)
taps = taps / norm[:, None]                          # the emulator expects normalized taps
cirs["norm"] = norm
cirs["taps"] = np.stack([taps.real, taps.imag], axis=-1)
cirs["delays"] = DELAYS

args.folder.mkdir(parents=True, exist_ok=True)
cirs.tofile(args.folder / "cirs.bin")
config = {"num_taps": len(DELAYS), "num_cirs": num_cirs, "sigma_scaling": args.sigma * float(np.linalg.norm(GAINS)), "sigma_max": 4 * args.sigma}
(args.folder / "config.json").write_text(json.dumps({"channel_emulation": config}, indent=4))
print(f"{num_cirs} CIRs ({args.slots} slots) in {args.folder}")
