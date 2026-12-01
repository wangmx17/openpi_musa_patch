# OpenPI MUSA patch

This patch tree contains the MUSA compatibility and performance changes used by the OpenPI PyTorch training entrypoints.

The tree keeps generic image preparation, SigLIP layout, fused operations, segmented checkpointing, and profiling paths.

The training, profiling, and accuracy entrypoints enable `attention,mlp` segmented checkpointing on all 18 layers by default, with `OPENPI_LAYER_CHECKPOINT=all`. Set `OPENPI_SEGMENTED_CHECKPOINT=none` to restore the previous unsegmented default (`OPENPI_LAYER_CHECKPOINT=0-14`), or set both variables explicitly to select another policy.

The following specialized paths are excluded from this copy:

- dataset-specific empty-camera removal;
- dataset-specific text-padding truncation;
- PI05 action-loss-only final prefix MLP removal;
- experimental Gemma Flash attention replacement.

Gemma uses the existing eager attention path with regional `torch.compile`.

Run from the OpenPI project root:

```bash
bash openpi_musa_patch/scripts/run_train.sh
bash openpi_musa_patch/scripts/run_profile.sh
```

The launchers use the workspace Python environment by default. Set `VENV_PY` when the environment is elsewhere. Runtime logs, traces, caches, and checkpoints are ignored by Git.

## pi05_libero inference

See [the step-by-step inference guide](inference/README.md). The inference entrypoint uses unmodified official OpenPI and defaults to torch.compile(sample_actions, mode="default"); it does not load training bootstrap or optional training optimizations.
