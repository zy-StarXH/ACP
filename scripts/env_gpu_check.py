#!/usr/bin/env python3
"""E03: CUDA compute and GPU memory verification using the project Conda Python.

Runs real CUDA kernels (matmul fp32/bf16, elementwise) and explicit allocations;
does not train any model. Writes artifacts/phase0/gpu/gpu_check.{json,txt}.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_common import ensure_nvidia_lib_path  # noqa: E402

ensure_nvidia_lib_path()
OUT_DIR = ROOT / "artifacts" / "phase0" / "gpu"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run(cmd: list[str]) -> dict:
    p = subprocess.run(cmd, capture_output=True, text=True)
    return {"cmd": cmd, "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}


def main() -> int:
    rec: dict = {"timestamp": datetime.now().astimezone().isoformat(), "python": sys.executable}
    rec["nvidia_smi_full"] = run(
        ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,memory.free,memory.used,driver_version,compute_cap,utilization.gpu",
         "--format=csv"]
    )
    (OUT_DIR / "nvidia_smi_before.txt").write_text(rec["nvidia_smi_full"]["stdout"])

    import torch

    rec["torch"] = {
        "version": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
    }
    if not torch.cuda.is_available():
        rec["error"] = "torch.cuda.is_available() is False"
        (OUT_DIR / "gpu_check.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(json.dumps(rec, indent=2))
        return 1

    idx = 0
    props = torch.cuda.get_device_properties(idx)
    rec["device"] = {
        "name": props.name,
        "capability": list(torch.cuda.get_device_capability(idx)),
        "total_memory_bytes": props.total_memory,
        "total_memory_MiB": round(props.total_memory / 2**20, 2),
        "multi_processor_count": props.multi_processor_count,
        "major": props.major,
        "minor": props.minor,
    }
    rec["memory_info_before"] = dict(
        zip(["free_bytes", "total_bytes"], [int(x) for x in torch.cuda.mem_get_info(idx)])
    )

    device = torch.device("cuda", idx)
    torch.manual_seed(0)
    # 1) Correctness check of CUDA matmul + elementwise vs CPU reference.
    a_cpu = torch.randn(128, 64, dtype=torch.float32)
    b_cpu = torch.randn(64, 96, dtype=torch.float32)
    c_ref = a_cpu @ b_cpu
    c_gpu = (a_cpu.to(device) @ b_cpu.to(device)).cpu()
    rec["correctness"] = {
        "matmul_shape": [128, 64, 96],
        "max_abs_diff_vs_cpu": float((c_ref - c_gpu).abs().max()),
        "allclose_atol1e-3": bool(torch.allclose(c_ref, c_gpu, atol=1e-3, rtol=1e-3)),
    }

    # 2) Compute throughput benchmark (real CUDA kernels, timed with CUDA events).
    bench: dict = {}
    for dtype_name, dtype in [("float32", torch.float32), ("bfloat16", torch.bfloat16), ("float16", torch.float16)]:
        n = 8192
        x = torch.randn(n, n, dtype=dtype, device=device)
        y = torch.randn(n, n, dtype=dtype, device=device)
        # few warmup iterations
        for _ in range(3):
            z = x @ y
        torch.cuda.synchronize()
        iters = 20
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            z = x @ y
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / iters
        tflops = (2.0 * n * n * n) / (ms * 1e-3) / 1e12
        bench[dtype_name] = {
            "matmul_shape": [n, n, n],
            "iters": iters,
            "mean_ms": round(ms, 3),
            "TFLOPs": round(tflops, 2),
            "first_value": float(z[0, 0].float().item()),
        }
        del x, y, z
        torch.cuda.empty_cache()
    rec["compute_benchmark"] = bench

    # 3) Elementwise + reduction correctness (float64 to avoid fp32 accumulation error).
    t = torch.arange(1_000_000, dtype=torch.float64, device=device)
    s = (t * 2.0 + 1.0).sum().item()
    expected = float(sum(2.0 * i + 1.0 for i in range(1_000_000)))
    rel_err = abs(s - expected) / expected
    rec["elementwise_reduction"] = {
        "dtype": "float64",
        "n": 1_000_000,
        "gpu_sum": s,
        "reference_sum": expected,
        "abs_diff": abs(s - expected),
        "rel_err": rel_err,
        "tolerance_rel": 1e-12,
    }

    # 4) Memory allocation accounting.
    torch.cuda.reset_peak_memory_stats(device)
    alloc_bytes = 2 * 1024**3  # 2 GiB float32
    big = torch.empty(alloc_bytes // 4, dtype=torch.float32, device=device)
    big.fill_(3.5)
    torch.cuda.synchronize()
    rec["memory_test"] = {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "max_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "tensor_numel": int(big.numel()),
        "tensor_nbytes": int(big.numel() * big.element_size()),
        "sample_value": float(big[0].item()),
        "mem_get_info_after_alloc": dict(
            zip(["free_bytes", "total_bytes"], [int(x) for x in torch.cuda.mem_get_info(idx)])
        ),
    }
    del big
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    rec["memory_info_after_free"] = dict(
        zip(["free_bytes", "total_bytes"], [int(x) for x in torch.cuda.mem_get_info(idx)])
    )

    rec["nvidia_smi_after"] = run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,memory.used,utilization.gpu,temperature.gpu,power.draw",
         "--format=csv"]
    )
    (OUT_DIR / "nvidia_smi_after.txt").write_text(rec["nvidia_smi_after"]["stdout"])
    rec["ok"] = bool(
        rec["torch"]["cuda_available"]
        and rec["correctness"]["allclose_atol1e-3"]
        and rec["elementwise_reduction"]["rel_err"] < 1e-12
        and rec["memory_test"]["tensor_nbytes"] == alloc_bytes
    )

    (OUT_DIR / "gpu_check.json").write_text(json.dumps(rec, indent=2) + "\n")
    lines = [
        f"E03 GPU check {rec['timestamp']}",
        f"python: {sys.executable}",
        f"torch {torch.__version__} (CUDA {torch.version.cuda}, cuDNN {rec['torch']['cudnn_version']})",
        f"device: {rec['device']['name']} capability={rec['device']['capability']} SMs={rec['device']['multi_processor_count']} total_mem={rec['device']['total_memory_MiB']} MiB",
        f"correctness matmul max_abs_diff={rec['correctness']['max_abs_diff_vs_cpu']:.3e} allclose={rec['correctness']['allclose_atol1e-3']}",
        "compute benchmark (8192^3 matmul):",
    ]
    for k, v in bench.items():
        lines.append(f"  {k}: {v['mean_ms']:.3f} ms -> {v['TFLOPs']:.2f} TFLOP/s (z[0,0]={v['first_value']:.5f})")
    lines += [
        f"elementwise reduction (float64) sum diff={rec['elementwise_reduction']['abs_diff']} rel_err={rec['elementwise_reduction']['rel_err']:.3e}",
        f"memory test: allocated={rec['memory_test']['allocated_bytes']/2**30:.3f} GiB reserved={rec['memory_test']['reserved_bytes']/2**30:.3f} GiB peak_alloc={rec['memory_test']['max_allocated_bytes']/2**30:.3f} GiB peak_reserved={rec['memory_test']['max_reserved_bytes']/2**30:.3f} GiB",
        f"mem_get_info before={rec['memory_info_before']} after_alloc={rec['memory_test']['mem_get_info_after_alloc']} after_free={rec['memory_info_after_free']}",
        f"nvidia-smi after: {rec['nvidia_smi_after']['stdout'].strip()}",
        f"ok={rec['ok']}",
    ]
    (OUT_DIR / "gpu_check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
