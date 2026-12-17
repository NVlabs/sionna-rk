/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <ctime>
#include <iomanip>
#include <sstream>

// One producer per radio thread. Only the reporter sorts or writes logs.
// If the reporter falls behind, drop measurements rather than stall the RU.
struct SlotProfile {
    static constexpr unsigned capacity = 4096;
    struct Sample {
        float input, gpu, submit_wait, output, total;
        bool tx;
    };
    Sample samples[capacity];
    std::atomic<unsigned> written{0}, consumed{0}, dropped{0};

    static uint64_t now_ns() {
        timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
    }

    void record(Sample sample) {
        unsigned i = written.load(std::memory_order_relaxed);
        if (i - consumed.load(std::memory_order_acquire) == capacity) {
            dropped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        samples[i % capacity] = sample;
        written.store(i + 1, std::memory_order_release);
    }

    void report(bool flush) {
        const unsigned first = consumed.load(std::memory_order_relaxed);
        const unsigned end = written.load(std::memory_order_acquire);
        if (first == end || (!flush && end - first < capacity / 2)) return;
        const unsigned lost = dropped.exchange(0);
        for (const bool tx : {false, true}) {
            float values[capacity];
            unsigned n = 0;
            for (unsigned i = first; i != end; ++i)
                n += samples[i % capacity].tx == tx;
            if (!n) continue;
            std::ostringstream line;
            line << "chn_emu_profile " << (tx ? "tx" : "rx") << " n=" << n
                 << " dropped=" << lost << " p50/p99/p99.9/max" << std::fixed << std::setprecision(2);
            auto column = [&](const char *name, float Sample::*field) {
                unsigned j = 0;
                for (unsigned i = first; i != end; ++i) {
                    const Sample &s = samples[i % capacity];
                    if (s.tx == tx) values[j++] = s.*field;
                }
                std::sort(values, values + n);
                // Nearest rank, including partial batches at shutdown.
                line << ' ' << name << "_us=" << values[(n - 1) / 2] << '/'
                     << values[(99 * n - 1) / 100] << '/' << values[(999 * n - 1) / 1000]
                     << '/' << values[n - 1];
            };
            column("input", &Sample::input);
            column("gpu", &Sample::gpu);
            column("submit_wait", &Sample::submit_wait);
            column("output", &Sample::output);
            column("total", &Sample::total);
            fprintf(stderr, "%s\n", line.str().c_str());
        }
        consumed.store(end, std::memory_order_release);
    }
};
