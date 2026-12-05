import subprocess
import threading
import time
from prometheus_client import Gauge, start_http_server

# --- 1. Define GPU Prometheus Gauges ---
GPU_UTIL = Gauge("local_gpu_utilization_percent", "GPU compute utilization %", ["gpu_index", "gpu_name"])
GPU_MEM_USED = Gauge("local_gpu_memory_used_mb", "GPU VRAM used in MB", ["gpu_index", "gpu_name"])
GPU_TEMP = Gauge("local_gpu_temperature_celsius", "GPU temperature in C", ["gpu_index", "gpu_name"])
GPU_POWER = Gauge("local_gpu_power_draw_watts", "GPU power draw in Watts", ["gpu_index", "gpu_name"])


def poll_nvidia_smi(interval_seconds: int = 5) -> None:
    """Background loop that queries nvidia-smi and updates Prometheus gauges."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,utilization.gpu,memory.used,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    while True:
        try:
            output = subprocess.check_output(cmd, text=True).strip()
            for line in output.splitlines():
                idx, name, util, mem_used, temp, power = [x.strip() for x in line.split(",")]
                GPU_UTIL.labels(gpu_index=idx, gpu_name=name).set(float(util))
                GPU_MEM_USED.labels(gpu_index=idx, gpu_name=name).set(float(mem_used))
                GPU_TEMP.labels(gpu_index=idx, gpu_name=name).set(float(temp))
                GPU_POWER.labels(gpu_index=idx, gpu_name=name).set(float(power))
        except Exception as exc:
            print(f"nvidia-smi poll failed: {exc}")
        time.sleep(interval_seconds)


if __name__ == "__main__":
    start_http_server(8000, addr="0.0.0.0")

    # Start GPU polling in a daemon thread alongside your agent loop
    threading.Thread(target=poll_nvidia_smi, args=(5,), daemon=True).start()

    # ... call your existing run_agent() loop here ...
