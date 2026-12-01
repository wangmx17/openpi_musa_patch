# Isolated FSDP2 smoke runner

This directory is intentionally independent from the existing DDP launcher. It
loads the unchanged PyTorch trainer, replaces its DDP construction with MUSA
FSDP2, and shards parameter-owning modules after pretrained weights are loaded.

Run on r20 with:

```bash
NPROC=8 NUM_STEPS=2 bash openpi_musa_patch/fsdp2/scripts/run_train_fsdp2.sh
```

The initial smoke runner disables checkpoint writing so that model sharding and
the training forward/backward/optimizer path can be validated first. Resume and
sharded checkpoint conversion are intentionally separate follow-up work.
