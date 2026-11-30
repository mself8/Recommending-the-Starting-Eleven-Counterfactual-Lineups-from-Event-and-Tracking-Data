"""Runs a script on a shared GPU under a memory cap (the training code is not modified). python capped.py <script.py> [args…]
If the process exceeds GPU_MEM_FRAC (default 0.6 = about 28.4 GiB), only this process ends with an out-of-memory error (other jobs are not affected). At exit it prints the peak allocated and peak reserved memory. Results are not affected (only the memory cap)."""
import atexit, os, runpy, sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_MEM_FRAC", "0.6")))
    atexit.register(lambda: print(f"[capped] 최대 할당 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB · 최대 예약 {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB (상한 {os.environ.get('GPU_MEM_FRAC', '0.6')})", flush=True))
sys.argv = sys.argv[1:]; sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name="__main__")
