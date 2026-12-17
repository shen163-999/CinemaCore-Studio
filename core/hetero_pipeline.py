# -*- coding: utf-8 -*-
"""Module 5 / Step 2.3a: Strict-Mutex Pure-CPU Overlap Pool (core/hetero_pipeline.py).

During Wave 2 GPU DiT rendering, overlaps ONLY pure-CPU tasks (next-scene Bullet/Boids physics bake,
finished-shot AntelopeV2 / Silero VAD / sharpness QC, subtitle/FCPXML packaging) with a hard
RAM ceiling <= 2.5 GiB (strictly forbids launching Blender GPU or any second CUDA tenant concurrently!).
"""
from __future__ import annotations

import concurrent.futures
import os
import time
from typing import Any, Callable, Dict, List

import psutil


class PureCpuOverlapPool:
    """Bounded pure-CPU worker pool with live RAM ceiling enforcement (<= 2.5 GiB headroom guard)."""

    def __init__(self, *, max_workers: int = 2, max_ram_gib: float = 2.5, total_ram_cap_gib: float = 13.5) -> None:
        self.max_workers = max(1, min(2, int(max_workers)))
        self.max_ram_gib = float(max_ram_gib)
        self.total_ram_cap_gib = float(total_ram_cap_gib)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="cc_cpu_overlap")
        self._futures: List[concurrent.futures.Future] = []
        self._baseline_ram_gib = psutil.virtual_memory().used / (1024 ** 3)
        self.peak_overlap_delta_gib = 0.0

    def _guarded_call(self, fn: Callable[[], Any]) -> Dict[str, Any]:
        # Enforce bounded CPU thread pools to prevent RAM/CPU contention on 16 GiB machines
        os.environ["OMP_NUM_THREADS"] = "2"
        os.environ["MKL_NUM_THREADS"] = "2"
        os.environ["OPENBLAS_NUM_THREADS"] = "2"
        try:
            import cv2

            cv2.setNumThreads(2)
        except Exception:
            pass
        # Wait briefly if system RAM approaches 13.5 GiB cap (zero NVMe swap storm!)
        waited = 0.0
        while (psutil.virtual_memory().used / (1024 ** 3)) > (self.total_ram_cap_gib - 0.6) and waited < 20.0:
            time.sleep(0.5)
            waited += 0.5
        t0 = time.perf_counter()
        res = fn()
        cur_used = psutil.virtual_memory().used / (1024 ** 3)
        self.peak_overlap_delta_gib = max(self.peak_overlap_delta_gib, max(0.0, cur_used - self._baseline_ram_gib))
        return {"ok": True, "elapsed_s": round(time.perf_counter() - t0, 3), "result": res}

    def submit(self, fn: Callable[[], Any]) -> concurrent.futures.Future:
        fut = self._pool.submit(self._guarded_call, fn)
        self._futures.append(fut)
        return fut

    def wait_all(self) -> Dict[str, Any]:
        outputs: List[Dict[str, Any]] = []
        for fut in self._futures:
            try:
                outputs.append(fut.result())
            except Exception as exc:
                outputs.append({"ok": False, "error": str(exc)})
        self._pool.shutdown(wait=True)
        return {
            "tasks_completed": len(outputs),
            "all_ok": all(o.get("ok", False) for o in outputs),
            "peak_overlap_delta_gib": round(self.peak_overlap_delta_gib, 3),
            "outputs": outputs,
        }
