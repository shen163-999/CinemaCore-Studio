# -*- coding: utf-8 -*-
"""1Hz NVML + psutil Hardware Watchdog for CinemaCore V2 Dynamic.

Tracks dedicated VRAM, PyTorch allocated/reserved VRAM, Process RSS, Process Commit,
System RAM, Pagefile delta (MB), GPU utilization, and GPU temperature.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import psutil
import torch


class HardwareWatchdog:
    def __init__(self, out_jsonl: Path | None = None, interval_s: float = 1.0) -> None:
        self.out_jsonl = out_jsonl
        self.interval_s = float(interval_s)
        self.samples: List[Dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = psutil.Process(os.getpid())
        self._stage = "init"
        self._t0 = time.perf_counter()
        self._base_swap_mb = psutil.swap_memory().used / (1024 ** 2)
        self._nvml = None
        self._handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._nvml = None

    def set_stage(self, stage: str) -> None:
        self._stage = stage

    def sample_once(self) -> Dict[str, Any]:
        mi = self._proc.memory_info()
        vm = psutil.virtual_memory()
        sm = psutil.swap_memory()
        nvml_used_mb = 0.0
        gpu_util = 0
        gpu_temp = 0
        if self._nvml is not None and self._handle is not None:
            try:
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                nvml_used_mb = mem.used / (1024 ** 2)
                util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                gpu_util = int(util.gpu)
                gpu_temp = int(self._nvml.nvmlDeviceGetTemperature(self._handle, 0))
            except Exception:
                pass
        t_alloc = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        t_res = torch.cuda.memory_reserved() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        proc_commit = getattr(mi, "pagefile", mi.vms) / (1024 ** 2)
        return {
            "t_s": round(time.perf_counter() - self._t0, 2),
            "stage": self._stage,
            "nvml_vram_used_mb": round(nvml_used_mb, 1),
            "torch_alloc_mb": round(t_alloc, 1),
            "torch_reserved_mb": round(t_res, 1),
            "proc_rss_mb": round(mi.rss / (1024 ** 2), 1),
            "proc_commit_mb": round(proc_commit, 1),
            "sys_ram_used_mb": round(vm.used / (1024 ** 2), 1),
            "pagefile_delta_mb": round((sm.used / (1024 ** 2)) - self._base_swap_mb, 1),
            "gpu_util_pct": gpu_util,
            "gpu_temp_c": gpu_temp,
        }

    def _run(self) -> None:
        fh = None
        if self.out_jsonl is not None:
            self.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            fh = open(self.out_jsonl, "w", encoding="utf-8")
        try:
            while not self._stop.is_set():
                rec = self.sample_once()
                self.samples.append(rec)
                if fh is not None:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                self._stop.wait(self.interval_s)
        finally:
            if fh is not None:
                fh.close()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if not self.samples:
            self.samples.append(self.sample_once())
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        return {
            "samples": len(self.samples),
            "peak_nvml_vram_gib": round(max(s["nvml_vram_used_mb"] for s in self.samples) / 1024.0, 3),
            "peak_torch_alloc_gib": round(max(s["torch_alloc_mb"] for s in self.samples) / 1024.0, 3),
            "peak_torch_reserved_gib": round(max(s["torch_reserved_mb"] for s in self.samples) / 1024.0, 3),
            "peak_proc_rss_gib": round(max(s["proc_rss_mb"] for s in self.samples) / 1024.0, 3),
            "peak_proc_commit_gib": round(max(s["proc_commit_mb"] for s in self.samples) / 1024.0, 3),
            "peak_sys_ram_gib": round(max(s["sys_ram_used_mb"] for s in self.samples) / 1024.0, 3),
            "max_pagefile_delta_mb": round(max(s["pagefile_delta_mb"] for s in self.samples), 1),
            "max_gpu_temp_c": max(s["gpu_temp_c"] for s in self.samples),
        }
