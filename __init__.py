"""openpi_musa_patch — MUSA adaptation patch for the openpi PI05 trainer.

This directory is the ONLY place modified for Moore Threads MUSA support.
All code changes stay inside this package; the official openpi repo is never
touched. ``scripts/`` holds launch/entry scripts (run via torchrun);
``openpi_musa_patches/`` holds functional / optimization utilities imported by
those entry scripts.
"""
