"""
Gives the Colab GPU back when nobody is there to do it.

Releases the runtime when the GPU has done nothing for --idle minutes, or after --limit
minutes in any case. Logs are copied to Drive every 10 minutes.

    setsid nohup python scripts/colab_watchdog.py --limit 240 > /content/watchdog.log 2>&1 &
"""

import argparse
import glob
import os
import shutil
import subprocess
import time


def gpu_busy(samples: int = 10, pause: float = 6) -> bool:
    for _ in range(samples):
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        if any(int(x) > 0 for x in out.split() if x.isdigit()):
            return True
        time.sleep(pause)
    return False


def copy_logs(folder: str) -> None:
    os.makedirs(folder, exist_ok=True)
    for f in glob.glob("/content/*.log"):
        shutil.copy(f, folder)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--idle", type=float, default=30)
    p.add_argument("--limit", type=float, required=True)
    p.add_argument("--logs", default="/content/drive/MyDrive/Colab Notebooks/results/grpo_qwen3_v3/logs")
    args = p.parse_args()
    start = last_busy = time.time()
    copied = 0.0
    while True:
        if gpu_busy():
            last_busy = time.time()
        now = time.time()
        idle, total = (now - last_busy) / 60, (now - start) / 60
        print(f"{time.strftime('%H:%M:%S')} idle {idle:.0f} min, {total:.0f} of {args.limit:.0f} min", flush=True)
        stop = idle >= args.idle or total >= args.limit
        if stop or now - copied > 600:
            try:
                copy_logs(args.logs)
            except OSError as e:
                print("logs not copied:", e, flush=True)
            copied = now
        if stop:
            print("releasing the runtime", flush=True)
            time.sleep(90)          # lets Drive finish its uploads
            from google.colab import runtime
            runtime.unassign()
            return
        time.sleep(20)


if __name__ == "__main__":
    main()
