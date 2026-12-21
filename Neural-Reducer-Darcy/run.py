"""Run the Neural Reducer on the Darcy benchmark cases."""

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

# Use one BLAS thread for small dense products. The optional OpenMP
# assembly kernel has its own explicit thread count.
if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"

try:
    import numpy as np
    import scipy
    import torch

    from nr_darcy import CASES, NeuralReducer, load_case
except (ImportError, OSError) as exc:
    if __name__ != "__main__":
        raise
    raise SystemExit(
        f"Unable to load the Python dependencies for NR Darcy.\n"
        f"{exc}\n"
        "Install NumPy, SciPy and PyTorch in this Python environment.\n"
        "For GPU mode, install a CUDA-enabled PyTorch build first. "
        "See https://pytorch.org/get-started/locally/\n"
        "Then run: python -m pip install -r requirements.txt\n"
        "CPU mode after installation: python run.py --device cpu"
    ) from None


def cuda_unavailable_reason():
    if torch.version.cuda is None:
        return f"PyTorch {torch.__version__} has no NVIDIA CUDA support."
    # A small kernel tests device visibility, driver initialization and execution.
    try:
        probe = torch.zeros(1, device="cuda")
        torch.cuda.synchronize(probe.device)
    except RuntimeError as exc:
        return (
            f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}) could not run on a GPU. "
            f"{exc}"
        )
    return None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda",
                        help="Inference device (default: cuda). Auto falls back to CPU if needed.")
    parser.add_argument("--native", action="store_true", help="Use the locally compiled C++ integrator")
    parser.add_argument("--threads", type=int, default=8, help="OpenMP threads with --native")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--diagnostics", action="store_true",
                        help="Check the NR basis, prescribed pressure and reduced residual after timing")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.warmup < 0 or args.repeat < 1 or not 1 <= args.threads <= 256:
        parser.error("Require warmup >= 0, repeat >= 1 and threads in [1,256]")
    if args.device == "cpu":
        return args

    reason = cuda_unavailable_reason()
    if reason is None:
        args.device = "cuda"
    else:
        message = (
            f"CUDA is unavailable. {reason}\n"
            "GPU mode requires an accessible CUDA-capable NVIDIA GPU, a compatible NVIDIA "
            "driver and a CUDA-enabled build of PyTorch. Check GPU visibility with nvidia-smi.\n"
            "PyTorch installation: https://pytorch.org/get-started/locally/\n"
            "To run on the CPU: python run.py --device cpu"
        )
        if args.device == "cuda":
            parser.error(message)
        print(f"{message}\n--device auto selected CPU for this run.", file=sys.stderr, flush=True)
        args.device = "cpu"
    return args


def check_solution(nr, k, walls, p):
    checked, stats = nr.solve(k, walls, diagnostics=True)
    np.testing.assert_allclose(p, checked, rtol=1e-5, atol=1e-6)
    if (stats["free"], stats["total"], stats["interior_patches"], stats["boundary_patches"]) != (
            3600, 3844, 841, 120):
        raise ArithmeticError("Unexpected local or global dimensions")
    for key, tol in (("affine_max_abs", 1e-11), ("boundary_max_abs", 1e-11),
                     ("reduced_residual", 1e-9)):
        if not stats[key] < tol:
            raise ArithmeticError(f"Numerical check failed: {key} = {stats[key]}")
    return stats


def run_case(name, nr, args):
    k, walls = load_case(name)
    cuda = args.device == "cuda"
    samples = []
    first = None
    for index in range(args.warmup + args.repeat):
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        p = nr.solve(k, walls)
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if index >= args.warmup:
            samples.append(elapsed)
            if first is None:
                first = p.copy()
            else:
                np.testing.assert_allclose(p, first, rtol=1e-5, atol=1e-6)

    result = {"median_seconds": statistics.median(samples), "seconds": samples}
    folder = args.out / name
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "pressure.npy", p, allow_pickle=False)
    summary = f"{name:12}  {1000 * result['median_seconds']:8.3f} ms"
    if args.diagnostics:
        checks = check_solution(nr, k, walls, p)
        result.update(checks)
        summary += f"    reduced residual {checks['reduced_residual']:.2e}"
    print(summary, flush=True)
    return result


def main():
    args = parse_args()
    torch.set_num_threads(1)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    nr = NeuralReducer(args.device, native=args.native, threads=args.threads)
    config = {
        "device": args.device,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "inference": "BF16 mixed" if nr.predictor.mixed else "FP32",
        "tf32_allowed": args.device == "cuda",
        "assembly": "C++" if args.native else "NumPy",
        "assembly_threads_requested": args.threads if args.native else 1,
        "solver": "FP64 banded Cholesky", "numpy": np.__version__,
        "torch": str(torch.__version__), "scipy": scipy.__version__,
        "warmup": args.warmup, "repeat": args.repeat, "diagnostics": args.diagnostics,
    }
    print(f"NR Darcy | {args.device} | {config['inference']} | {config['assembly']} assembly")
    print(f"Per case: {args.warmup} warm-up, {args.repeat} measured, median online time")
    cases = CASES if args.case == "all" else [args.case]
    results = {name: run_case(name, nr, args) for name in cases}
    report = args.out / "summary.json"
    report.write_text(json.dumps({"config": config, "cases": results}, indent=2, allow_nan=False)
                      + "\n", encoding="utf-8")
    print(f"Saved {report}")


if __name__ == "__main__":
    main()
