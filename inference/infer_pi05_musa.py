#!/usr/bin/env python3
"""Run and benchmark pi05_libero on one MUSA GPU."""

import argparse
import dataclasses
from datetime import datetime
import json
import os
from pathlib import Path
import re
import time

import datetime as dt
import importlib.metadata
import os
from pathlib import Path
import sys
import subprocess

PATCH_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(os.environ.get("OPENPI_ROOT", PATCH_ROOT.parent / "openpi")).resolve()
DATA_ROOT = Path(os.environ.get("PI05_DATA_ROOT", PATCH_ROOT / "data")).resolve()
# These must be set before importing NumPy/Torch.
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(PATCH_ROOT / "cache/inductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(PATCH_ROOT / "cache/triton"))


def prepare_runtime():
    expected = "215abfb217dbac7d5f1273282331b9b1866c0479"
    head = subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], text=True).strip()
    if head != expected:
        raise RuntimeError(f"Expected OpenPI {expected}, got {head}")
    subprocess.run(["git", "-C", str(PROJECT_ROOT), "diff", "--exit-code", "HEAD", "--", "src", "examples/convert_jax_model_to_pytorch.py"], check=True)
    sys.path[:0] = [str(PROJECT_ROOT / "src"), str(PROJECT_ROOT)]
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.setdefault("OPENPI_DATA_HOME", str(DATA_ROOT / "cache/openpi"))
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(name, "1")
    if not hasattr(dt, "UTC"):
        dt.UTC = dt.timezone.utc

    # Preserve the delivered package; mirror only its version-check compatibility
    # shim. Record actual metadata before installing this process-local shim.
    version = importlib.metadata.version
    actual = {name: version(name) for name in (
        "torch", "torch_musa", "torchvision", "transformers", "huggingface-hub",
        "jax", "jaxlib", "flax", "orbax-checkpoint", "sentencepiece",
    )}
    if actual["transformers"] != "4.53.2":
        raise RuntimeError("This checkout requires Transformers 4.53.2 with transformers_replace applied")
    if actual["huggingface-hub"] == "2.2.0":
        def reported_version(name, *args, **kwargs):
            return "0.30.2" if name == "huggingface-hub" else version(name, *args, **kwargs)

        importlib.metadata.version = reported_version
    return actual



def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=DATA_ROOT / "checkpoints/pi05_libero_pytorch")
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-steps", type=int, default=10, help="Flow denoising steps, not environment steps")
    parser.add_argument("--prompt", help="Override the input task instruction")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--benchmark-iterations", type=int, default=100, help="Additional timed calls after warmup")
    parser.add_argument("--warmup", type=int, default=10, help="Untimed calls before the optional benchmark")
    parser.add_argument("--reference-actions", type=Path, help="Compare output with a matching eager run before benchmarking")
    parser.add_argument("--validation-atol", type=float, default=0.01)
    parser.add_argument("--validation-rtol", type=float, default=0.01)
    parser.add_argument("--check-only", action="store_true", help="Check inputs/imports without loading model or using GPU")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--random-input", action="store_true", help="Synthetic smoke input; not a task success evaluation")
    inputs.add_argument("--observation", type=Path, help="NPZ with observation/image, observation/wrist_image, observation/state, prompt")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    os.sched_setaffinity(0, {int(x) for x in os.environ.get("PI05_CPU_CORES", "0,1,2,3,4,5,6,7").split(",")})
    compile_mode = "default"
    if not re.fullmatch(r"musa(?::\d+)?", args.device) or args.num_steps < 1:
        parser.error("Use --device musa:N and a positive --num-steps")
    if args.benchmark_iterations < 0 or args.warmup < 0:
        parser.error("Benchmark iterations and warmup must be nonnegative")
    versions = prepare_runtime()
    import numpy as np
    import torch
    import torch_musa  # noqa: F401: register the MUSA backend
    from openpi.policies import libero_policy, policy_config
    from openpi.training.config import get_config

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.random_input = args.observation is None
    if args.random_input:
        observation = libero_policy.make_libero_example()
        observation["prompt"] = "pick up the cup"
    else:
        with np.load(args.observation, allow_pickle=False) as data:
            observation = {key: data[key] for key in data.files}
        if "prompt" in observation:
            observation["prompt"] = str(observation["prompt"].item())
    if args.prompt is not None:
        observation["prompt"] = args.prompt
    if not isinstance(observation.get("prompt"), str) or not observation["prompt"].strip():
        parser.error("Provide a nonempty prompt in the NPZ or with --prompt")
    for key in ("observation/image", "observation/wrist_image"):
        value = observation.get(key)
        if value is None or value.ndim != 3 or value.shape[-1] != 3 or value.dtype != np.uint8:
            parser.error(f"{key} must be an H x W x 3 uint8 RGB image")
    state = np.asarray(observation.get("observation/state"), dtype=np.float32)
    if state.shape != (8,) or not np.isfinite(state).all():
        parser.error("observation/state must be 8 finite numbers")
    observation["observation/state"] = state
    checkpoint = args.checkpoint_dir.resolve()
    missing = [str(p) for p in (
        checkpoint / "model.safetensors",
        checkpoint / "assets/physical-intelligence/libero/norm_stats.json",
        Path(os.environ["OPENPI_DATA_HOME"]) / "big_vision/paligemma_tokenizer.model",
    ) if not p.is_file()]
    if missing:
        parser.error("Required files missing (run conversion first): " + ", ".join(missing))
    config = get_config("pi05_libero")
    if compile_mode:
        import torch._dynamo
        torch._dynamo.config.suppress_errors = False
    config = dataclasses.replace(config, model=dataclasses.replace(config.model, pytorch_compile_mode=compile_mode))
    if args.check_only:
        print("Preflight passed; inputs and imports checked, no model loaded or GPU computation performed.")
        return
    if not torch.musa.is_available():
        raise RuntimeError("MUSA is unavailable")
    device = torch.device(args.device)
    index = device.index if device.index is not None else 0
    if index >= torch.musa.device_count():
        raise ValueError(f"Device does not exist: {args.device}")
    torch.musa.set_device(index)
    torch.musa.manual_seed(args.seed)
    output = args.output_dir or DATA_ROOT / "results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    noise = np.random.default_rng(args.seed).standard_normal(
        (config.model.action_horizon, config.model.action_dim)
    ).astype(np.float32)
    np.savez(output / "observation.npz", **observation)
    np.save(output / "noise.npy", noise)
    print(f"Loading {checkpoint} on {args.device}", flush=True)
    policy = policy_config.create_trained_policy(
        config, checkpoint, pytorch_device=str(device), sample_kwargs={"num_steps": args.num_steps}
    )
    parameter_devices = {str(p.device) for p in policy._model.parameters()}
    if parameter_devices != {f"musa:{index}"}:
        raise RuntimeError(f"Unexpected model placement: {parameter_devices}")
    torch.musa.reset_peak_memory_stats()
    torch.musa.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        result = policy.infer(observation, noise=noise)
    torch.musa.synchronize()
    elapsed = time.perf_counter() - start
    actions = np.asarray(result["actions"])
    expected = (config.model.action_horizon, 7)
    if actions.shape != expected or not np.isfinite(actions).all():
        raise RuntimeError(f"Invalid actions: expected finite {expected}, got {actions.shape}")
    np.save(output / "actions.npy", actions)
    validation = None
    if args.reference_actions:
        reference = np.load(args.reference_actions, allow_pickle=False)
        if reference.shape != actions.shape or not np.isfinite(reference).all():
            raise ValueError("Invalid reference actions")
        difference = actions.astype(np.float64) - reference.astype(np.float64)
        validation = {"reference": str(args.reference_actions), "atol": args.validation_atol,
                      "rtol": args.validation_rtol, "max_abs": float(np.max(np.abs(difference))),
                      "mean_abs": float(np.mean(np.abs(difference))),
                      "relative_l2": float(np.linalg.norm(difference) / max(np.linalg.norm(reference), 1e-12)),
                      "passed": bool(np.allclose(actions, reference, atol=args.validation_atol, rtol=args.validation_rtol))}
        (output / "validation.json").write_text(json.dumps(validation, indent=2))
        if not validation["passed"]:
            raise RuntimeError(f"Output comparison failed; timing skipped: {validation}")
    report = {"checkpoint": str(checkpoint), "device": str(device), "config": "pi05_libero",
              "versions": versions, "seed": args.seed, "denoising_steps": args.num_steps,
              "compile": compile_mode, "validation": validation,
              "input_kind": "synthetic" if args.random_input else "observation_npz",
              "prompt": observation["prompt"], "actions_shape": list(actions.shape),
              "actions": actions.tolist(), "first_call_wall_seconds": elapsed,
              "timing_note": "Synchronized policy.infer wall time: preprocessing, model and CPU output; excludes model load.",
              "parameter_devices": sorted(parameter_devices), "torch_num_threads": torch.get_num_threads(),
              "cpu_affinity": sorted(os.sched_getaffinity(0)), "gpu_name": torch.musa.get_device_name(index)}
    if args.benchmark_iterations:
        latencies = []
        benchmark_actions = []
        max_difference = 0.0
        max_reference_difference = 0.0
        with torch.inference_mode():
            for _ in range(args.warmup):
                policy.infer(observation, noise=noise)
            for iteration in range(args.benchmark_iterations):
                torch.musa.synchronize()
                start = time.perf_counter()
                current = policy.infer(observation, noise=noise)
                torch.musa.synchronize()
                milliseconds = (time.perf_counter() - start) * 1000
                current_actions = np.asarray(current["actions"])
                if current_actions.shape != expected or not np.isfinite(current_actions).all():
                    raise RuntimeError(f"Invalid benchmark actions at iteration {iteration}")
                if args.reference_actions:
                    max_reference_difference = max(
                        max_reference_difference, float(np.max(np.abs(current_actions - reference)))
                    )
                    if not np.allclose(current_actions, reference, atol=args.validation_atol, rtol=args.validation_rtol):
                        raise RuntimeError(f"Benchmark output comparison failed at iteration {iteration}")
                benchmark_actions.append(current_actions.copy())
                max_difference = max(max_difference, float(np.max(np.abs(current_actions - actions))))
                latencies.append(milliseconds)
                print(f"iteration={iteration + 1} wall_ms={milliseconds:.3f}", flush=True)
        mean_ms = float(np.mean(latencies))
        report["benchmark"] = {
            "warmup_calls_after_first": args.warmup, "iterations": args.benchmark_iterations,
            "latencies_ms": latencies, "mean_ms": mean_ms,
            "p50_ms": float(np.median(latencies)), "p95_ms": float(np.percentile(latencies, 95)),
            "min_ms": min(latencies), "max_ms": max(latencies), "std_ms": float(np.std(latencies)),
            "action_chunks_per_second": 1000 / mean_ms,
            "max_abs_difference_from_first_call": max_difference,
            "max_abs_difference_from_reference": max_reference_difference if args.reference_actions else None,
            "input_protocol": "Same observation and fixed starting noise for every call; synthetic unless NPZ specified",
        }
        np.save(output / "benchmark_actions.npy", np.stack(benchmark_actions))
    report["peak_memory_allocated_mib"] = torch.musa.max_memory_allocated() / 1024**2
    report["peak_memory_reserved_mib"] = torch.musa.max_memory_reserved() / 1024**2
    if compile_mode:
        from torch._dynamo.utils import counters
        report["compile_counters"] = {
            group: {str(key): value for key, value in counters[group].items()}
            for group in ("frames", "stats", "inductor", "graph_break")
        }
    (output / "result.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Saved inputs, noise and actions: {output}")


if __name__ == "__main__":
    main()
