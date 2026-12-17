#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""
Simple FlexRIC xApp - Monitor MCS and BLER every 2 seconds
Subscribes to MAC statistics and prints MCS and BLER values
"""

# [DOC_START]
import xapp_sdk as ric
import time
import signal
import sys

# Global variables to keep references alive and handle state
mac_handlers = []
mac_callbacks = []

def signal_handler(sig, frame):
    print("\nCleaning up...")
    for handler in mac_handlers:
        try:
            ric.rm_report_mac_sm(handler)
        except Exception as e:
            print(f"Error removing handler: {e}")
    print("Cleanup complete")
    sys.exit(0)

# Define a callback class to handle MAC statistics
class MCSMonitorCallback(ric.mac_cb):
    def __init__(self, node_id):
        # Initialize the base class if necessary (SWIG usually requires this)
        ric.mac_cb.__init__(self)
        self.node_id = node_id
        self.last_print_time = 0

    def handle(self, ind):
        current_time = time.time()

        # Print every 2 seconds
        if (current_time - self.last_print_time) < 2.0:
            return

        self.last_print_time = current_time
        print(f"\n[{time.strftime('%H:%M:%S')}] Node {self.node_id}", flush=True)

        if hasattr(ind, 'ue_stats') and len(ind.ue_stats) > 0:
            for ue in ind.ue_stats:
                rnti = ue.rnti if hasattr(ue, 'rnti') else 0
                print(f"  RNTI: {rnti} (0x{rnti:04x})", flush=True)

                if hasattr(ue, 'dl_mcs1'):
                    bler = ue.dl_bler if hasattr(ue, 'dl_bler') else 0.0
                    print(f"    DL MCS: {ue.dl_mcs1}, BLER: {bler:.3f}", flush=True)

                if hasattr(ue, 'ul_mcs1'):
                    bler = ue.ul_bler if hasattr(ue, 'ul_bler') else 0.0
                    print(f"    UL MCS: {ue.ul_mcs1}, BLER: {bler:.3f}", flush=True)
        else:
            print("  No active UEs", flush=True)

def main():
    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Initialize RIC
    ric.init()

    subscribed_nodes = set()
    waiting_for_nodes = False
    print("Monitoring... Press Ctrl+C to stop")

    while True:
        nodes = ric.conn_e2_nodes()
        if not nodes and not waiting_for_nodes:
            print("No E2 nodes found. Retrying...", flush=True)
            waiting_for_nodes = True
        elif nodes:
            waiting_for_nodes = False

        for node in nodes:
            node_key = str(node.id)
            if node_key in subscribed_nodes:
                continue

            print(f"Subscribing to node: Global E2 Node ID: {node.id}")
            cb = MCSMonitorCallback(node.id)
            mac_callbacks.append(cb) # Keep callback object alive

            # One report per second is sufficient for a two-second display.
            handler = ric.report_mac_sm(node.id, ric.Interval_ms_1000, cb)
            mac_handlers.append(handler)
            subscribed_nodes.add(node_key)

        time.sleep(1)
# [DOC_END]

if __name__ == "__main__":
    main()
