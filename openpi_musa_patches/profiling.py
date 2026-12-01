"""Capture two steady training steps per selected MUSA rank."""

import os
import sys
import tempfile
from pathlib import Path


musa_library = "/usr/local/musa/lib"
library_path = os.environ.get("LD_LIBRARY_PATH", "")
if musa_library not in library_path.split(":"):
    os.environ["LD_LIBRARY_PATH"] = f"{musa_library}:{library_path}" if library_path else musa_library

import torch
from torch.profiler import ProfilerActivity, profile, schedule


def _load_trainer():
    if os.environ.get("PROFILE_BACKEND", "ddp").strip().lower() != "ddp":
        raise ValueError("Only DDP profiling is supported")

    import openpi_musa_patch.scripts.train_pytorch as trainer

    return trainer, Path(trainer.__file__)


def _sanitize_chrome_trace(path: Path) -> int:
    header = '"name": "'
    terminators = ('", "pid":', '", "', '"}')

    def has_raw_quote(value: str) -> bool:
        backslashes = 0
        for character in value:
            if character == "\\":
                backslashes += 1
            elif character == '"':
                if backslashes % 2 == 0:
                    return True
                backslashes = 0
            else:
                backslashes = 0
        return False

    descriptor, temporary_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(descriptor)
    repaired = 0
    try:
        with path.open(encoding="utf-8", errors="replace") as source, open(
            temporary_path, "w", encoding="utf-8"
        ) as destination:
            for line in source:
                index = line.find(header)
                if index != -1:
                    value_start = index + len(header)
                    value_end = -1
                    for terminator in terminators:
                        value_end = line.find(terminator, value_start)
                        if value_end != -1:
                            break
                    if value_end != -1:
                        value = line[value_start:value_end]
                        if has_raw_quote(value):
                            escaped = value.replace("\\", "\\\\").replace('"', '\\"')
                            line = line[:value_start] + escaped + line[value_end:]
                            repaired += 1
                destination.write(line)
        if repaired:
            os.replace(temporary_path, path)
        else:
            os.remove(temporary_path)
    except BaseException:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise
    return repaired


def main() -> None:
    trainer, spawn_main_file = _load_trainer()
    sys.modules["__main__"].__file__ = str(spawn_main_file)
    trainer.init_logging()

    if os.environ.get("PROFILE_SKIP_CHECKPOINT", "1") == "1":
        trainer.save_checkpoint = lambda *args, **kwargs: None
        print("[profiler] checkpoint saving disabled", flush=True)

    rank = int(os.environ.get("RANK", "0"))
    selected_ranks = os.environ.get("PROFILE_RANKS", "all")
    if selected_ranks != "all" and rank not in {
        int(selected_rank) for selected_rank in selected_ranks.split(",") if selected_rank
    }:
        trainer.train_loop(trainer._config.cli())
        return

    if not hasattr(torch, "musa") or not torch.musa.is_available() or not hasattr(ProfilerActivity, "MUSA"):
        raise RuntimeError("MUSA device profiling is unavailable")

    start_step = int(os.environ.get("PROFILE_START_STEP", "2"))
    if start_step < 2:
        raise ValueError("PROFILE_START_STEP must be at least 2")
    warmup_steps = int(os.environ.get("PROFILE_WARMUP_STEPS", "1"))
    active_steps = int(os.environ.get("PROFILE_ACTIVE_STEPS", "2"))
    if warmup_steps < 0 or active_steps < 1:
        raise ValueError("PROFILE_WARMUP_STEPS must be non-negative and PROFILE_ACTIVE_STEPS must be positive")
    profile_start_after = start_step - warmup_steps - 1
    if profile_start_after < 0:
        raise ValueError("PROFILE_START_STEP must be greater than PROFILE_WARMUP_STEPS")
    profiler_windows = warmup_steps + active_steps

    with_stack = os.environ.get("PROFILE_STACK", "0") == "1"
    if with_stack:
        print("[profiler] Python stack capture enabled", flush=True)
    output_prefix = Path(
        os.environ.get(
            "PROFILE_OUTPUT", str(Path(__file__).resolve().parents[1] / "profile" / "trace")
        )
    )
    trace_path = output_prefix.parent / f"{output_prefix.name}_rank{rank}.json"
    original_step = torch.optim.AdamW.step
    active_profiler = None
    completed_profiler = None
    optimizer_steps = 0
    windows = 0
    print(
        f"[profiler rank{rank}] capturing optimizer steps {start_step}-{start_step + active_steps - 1} "
        f"after {warmup_steps} warmup steps",
        flush=True,
    )

    def profiled_step(optimizer, *args, **kwargs):
        nonlocal active_profiler, completed_profiler, optimizer_steps, windows
        result = original_step(optimizer, *args, **kwargs)
        if active_profiler is None and completed_profiler is None and optimizer_steps == profile_start_after:
            active_profiler = profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA],
                schedule=schedule(wait=0, warmup=warmup_steps, active=active_steps, repeat=1),
                with_stack=with_stack,
            )
            active_profiler.start()
            print(
                f"[profiler rank{rank}] profiling window started before warmup step {profile_start_after + 1}",
                flush=True,
            )
        elif active_profiler is not None:
            active_profiler.step()
            windows += 1
            if windows == profiler_windows:
                active_profiler.stop()
                completed_profiler = active_profiler
                active_profiler = None
        optimizer_steps += 1
        return result

    torch.optim.AdamW.step = profiled_step
    try:
        trainer.train_loop(trainer._config.cli())
    finally:
        torch.optim.AdamW.step = original_step
        if active_profiler is not None:
            active_profiler.stop()
            print(
                f"[profiler rank{rank}] incomplete capture: {windows}/{profiler_windows} windows",
                flush=True,
            )
        if completed_profiler is not None:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            completed_profiler.export_chrome_trace(str(trace_path))
            if with_stack:
                repaired = _sanitize_chrome_trace(trace_path)
                if repaired:
                    print(f"[profiler rank{rank}] repaired {repaired} trace lines", flush=True)
            print(f"[profiler rank{rank}] trace -> {trace_path}", flush=True)
