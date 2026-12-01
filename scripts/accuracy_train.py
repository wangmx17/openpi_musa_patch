"""Run training while recording one loss value per optimizer step."""

import csv
import os
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import openpi_musa_patch.scripts.train_pytorch as trainer
import torch


def main() -> None:
    trainer.init_logging()

    if os.environ.get("OPENPI_SKIP_CHECKPOINT", "1") == "1":
        trainer.save_checkpoint = lambda *args, **kwargs: None
        print("[accuracy] checkpoint saving disabled", flush=True)

    loss_path = os.environ.get("LOSS_CSV")
    rank = int(os.environ.get("RANK", "0"))
    original_backward = torch.Tensor.backward
    step = 0

    if loss_path and rank == 0:
        path = Path(loss_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(["step", "loss"])

        def backward_and_record(tensor, *args, **kwargs):
            nonlocal step
            result = original_backward(tensor, *args, **kwargs)
            if tensor.ndim == 0:
                with path.open("a", newline="", encoding="utf-8") as handle:
                    csv.writer(handle).writerow([step, f"{tensor.detach().item():.8f}"])
                step += 1
            return result

        torch.Tensor.backward = backward_and_record
        print(f"[accuracy] writing loss -> {path}", flush=True)

    try:
        trainer.train_loop(trainer._config.cli())
    finally:
        torch.Tensor.backward = original_backward


if __name__ == "__main__":
    main()
