# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the CUDA runtime in a Thor radio image without installing Python packages."""

import ctypes as ct


cuda = ct.CDLL("libcudart.so")
cuda.cudaGetErrorString.restype = ct.c_char_p


def check(operation, *args):
    status = operation(*args)
    if status:
        message = cuda.cudaGetErrorString(status).decode()
        raise SystemExit(f"Thor CUDA check: {operation.__name__} failed ({status}): {message}")


def device_attribute(attribute):
    value = ct.c_int()
    check(cuda.cudaDeviceGetAttribute, ct.byref(value), attribute, 0)
    return value.value


# cudaDevAttrComputeCapabilityMajor / Minor from CUDA's driver_types.h.
major, minor = device_attribute(75), device_attribute(76)
if (major, minor) != (11, 0):
    raise SystemExit(f"Expected Thor (sm_110), found sm_{major}{minor} on device 0")

ptr = ct.c_void_p()
check(cuda.cudaMalloc, ct.byref(ptr), ct.c_size_t(4096))
check(cuda.cudaFree, ptr)
print("Thor CUDA check passed: sm_110, 4 KiB allocated and freed")
