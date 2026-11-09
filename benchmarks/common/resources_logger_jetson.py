"""Background logger for the NVIDIA Jetson devices (tegrastats) plus CPU and RSS (psutil).

Writes the same columns as the GPU logger (``resources_logger.py``), so both produce the same file format:

* power.draw [W]       -> VDD_IN of tegrastats (main power input of the module), mW converted to W
* utilization.gpu [%]  -> GR3D_FREQ of tegrastats
* memory.used [MB]     -> used RAM of the whole device (CPU and GPU share the memory)

``tegrastats`` does not print a timestamp or a device name, so the timestamp is generated here and
the name column always contains ``"Orin Nano iGPU"`` (also on the Orin NX). Do not use this column
to identify the device.
"""
import csv
import os
import re
import subprocess
import threading
from datetime import datetime

import psutil

HEADER = [
    "timestamp", "gpu_name", "power.draw [W]", "utilization.gpu [%]", "memory.used [MB]",
    "cpu.usage.total [%]", "cpu.proc.raw [%]", "cpu.proc.norm [%]", "rss.now [MiB]",
]


class ResourcesLogger:
    def __init__(self, filename="jetson_logs.csv", interval=1.0, new_file=True):
        self.filename = filename
        self.new_file = new_file
        self.interval = interval
        self.thread = None
        self._stop_event = threading.Event()
        self.process = None

        # tegrastats fields, e.g. "RAM 3812/7620MB", "GR3D_FREQ 0%", "VDD_IN 8174mW/8174mW"
        self.ram_pattern = re.compile(r"RAM (\d+)/\d+MB")
        self.gpu_pattern = re.compile(r"GR3D_FREQ (\d+)%")
        self.pwr_pattern = re.compile(r"VDD_IN (\d+)mW")

    def _log_loop(self):
        with open(self.filename, "a", newline="") as f:
            writer = csv.writer(f)
            if self.new_file:
                writer.writerow(HEADER)

            proc = psutil.Process(os.getpid())
            n_cpus = psutil.cpu_count(logical=True) or 1

            # Prime the counters: the first call is a baseline and would otherwise return ~0.0
            _ = psutil.cpu_percent(interval=None)
            _ = proc.cpu_percent(interval=None)

            teg_interval_ms = int(self.interval * 1000)
            self.process = subprocess.Popen(
                ["tegrastats", "--interval", str(teg_interval_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            while not self._stop_event.is_set():
                line = self.process.stdout.readline()
                if not line:
                    break  # tegrastats ended or failed
                line = line.strip()
                if not line:
                    continue

                ram_match = self.ram_pattern.search(line)
                gpu_match = self.gpu_pattern.search(line)
                pwr_match = self.pwr_pattern.search(line)

                mem_used = ram_match.group(1) if ram_match else "0"
                gpu_util = gpu_match.group(1) if gpu_match else "0"
                power_draw = str(float(pwr_match.group(1)) / 1000.0) if pwr_match else "0.0"  # mW -> W

                cpu_system = psutil.cpu_percent(interval=None)
                cpu_proc_raw = proc.cpu_percent(interval=None)
                cpu_proc_norm = cpu_proc_raw / n_cpus
                rss_now_mb = proc.memory_info().rss / (1024 * 1024)

                timestamp = datetime.now().strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]

                writer.writerow([
                    timestamp,
                    "Orin Nano iGPU",  # fixed label, see module docstring
                    power_draw,
                    gpu_util,
                    mem_used,
                    cpu_system,
                    cpu_proc_raw,
                    cpu_proc_norm,
                    rss_now_mb,
                ])
                f.flush()

    def start(self):
        self._stop_event.clear()
        self.thread = threading.Thread(target=self._log_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self._stop_event.set()
        if self.process:  # stop tegrastats cleanly
            self.process.terminate()
            self.process.wait()
        if self.thread is not None:
            self.thread.join()
