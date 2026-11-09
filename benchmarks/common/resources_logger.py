"""Background logger for GPU power, utilization and memory (nvidia-smi) plus CPU and RSS (psutil).

Used by all GPU benchmarks (LLM, VLM, speech). A thread calls ``nvidia-smi`` about once per
second and appends one row per GPU to a CSV file:

    timestamp, gpu_name, power.draw [W], utilization.gpu [%], memory.used [MiB],
    cpu.usage.total [%], cpu.proc.raw [%], cpu.proc.norm [%], rss.now [MiB]

The CPU values come from psutil: system-wide CPU utilization, the CPU utilization of the
benchmark process (raw, can exceed 100 % on several cores, and normalized by the number of
logical CPUs) and the resident set size of the benchmark process.

``visible_devices_only=True`` restricts the query to the GPUs listed in ``CUDA_VISIBLE_DEVICES``.
This is needed on machines where ``nvidia-smi`` shows more GPUs than the benchmark uses. If
``nvidia-smi`` only shows the GPUs of the benchmark, the default (``False``) is enough.
"""
import csv
import os
import subprocess
import threading
import time

import psutil

HEADER = [
    "timestamp", "gpu_name", "power.draw [W]", "utilization.gpu [%]", "memory.used [MiB]",
    "cpu.usage.total [%]", "cpu.proc.raw [%]", "cpu.proc.norm [%]", "rss.now [MiB]",
]


class ResourcesLogger:
    def __init__(self, filename="gpu_logs.csv", interval=1, new_file=True, visible_devices_only=False):
        self.filename = filename
        self.new_file = new_file
        self.interval = interval
        self.thread = None
        self._stop_event = threading.Event()

        self.query_fields = "timestamp,name,power.draw,utilization.gpu,memory.used"
        if visible_devices_only:
            # visible_devices_only: only query the GPUs from CUDA_VISIBLE_DEVICES (if it lists plain indices)
            cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            gpu_sel = None
            if cvd and all(part.strip().isdigit() for part in cvd.split(",")):
                gpu_sel = ",".join(part.strip() for part in cvd.split(","))
            self.command = ["nvidia-smi"]
            if gpu_sel is not None:
                self.command += ["-i", gpu_sel]
            self.command += [f"--query-gpu={self.query_fields}", "--format=csv,noheader,nounits"]
        else:
            self.command = ["nvidia-smi", f"--query-gpu={self.query_fields}", "--format=csv,noheader,nounits"]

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

            while not self._stop_event.is_set():
                result = subprocess.run(self.command, capture_output=True, text=True)
                lines = result.stdout.strip().splitlines()

                cpu_system = psutil.cpu_percent(interval=None)       # system CPU % since the last call
                cpu_proc_raw = proc.cpu_percent(interval=None)       # process CPU %, can exceed 100 %
                cpu_proc_norm = cpu_proc_raw / n_cpus                # normalized to 0-100 %
                rss_now_mb = proc.memory_info().rss / (1024 * 1024)

                for line in lines:  # one line per GPU
                    row = [x.strip() for x in line.split(",")]
                    row.append(cpu_system)
                    row.append(cpu_proc_raw)
                    row.append(cpu_proc_norm)
                    row.append(rss_now_mb)
                    writer.writerow(row)

                f.flush()
                time.sleep(self.interval)

    def start(self):
        self._stop_event.clear()
        self.thread = threading.Thread(target=self._log_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self._stop_event.set()
        if self.thread is not None:
            self.thread.join()
