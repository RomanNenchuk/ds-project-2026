"""CPU / RAM / GPU usage of the machine running the API."""
from __future__ import annotations

import shutil
import subprocess
from typing import Any

import psutil


def _gpu() -> list[dict[str, Any]]:
    """GPU stats via nvidia-smi if available; empty list otherwise."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, check=True).stdout
        gpus = []
        for line in out.strip().splitlines():
            name, util, used, total = [x.strip() for x in line.split(",")]
            gpus.append({"name": name, "util_percent": float(util),
                         "mem_used_mb": float(used), "mem_total_mb": float(total)})
        return gpus
    except Exception:
        return []


def system_resources() -> dict[str, Any]:
    """Snapshot of resource usage (system-wide and of the API process)."""
    proc = psutil.Process()
    vm = psutil.virtual_memory()
    return {
        "cpu_percent": psutil.cpu_percent(interval=0.2),
        "cpu_count": psutil.cpu_count(),
        "ram_percent": vm.percent,
        "ram_used_gb": round(vm.used / 1e9, 2),
        "ram_total_gb": round(vm.total / 1e9, 2),
        "process_rss_mb": round(proc.memory_info().rss / 1e6, 1),
        "gpus": _gpu(),
    }
