# Delivery validation — 2026-12-01

Fresh container from image digest a49c4bd470943ee6ae9e3c0805428e13ee3bf191c76027a85209ff433accb201; official OpenPI 215abfb217dbac7d5f1273282331b9b1866c0479 clean before and after setup/conversion/inference.

- setup.sh installed the 160 pinned dependencies and built TorchVision; import checks passed.
- GitHub LeRobot clone failed over HTTP/2 and stalled over HTTP/1.1. Validation reused an existing local checkout at the exact pinned commit. Remote download was not end-to-end validated; torchvision and weights also used verified existing downloads.
- Patch-owned converter completed with BF16 output SHA256 c492e031dd3e253c31879cf7a1b3c349ecd64affb65dcf17c9580d200ebefa0f, identical to prior output.
- Default bash inference/run.sh on an idle S5000 GPU0: first call 91.9676 s, 10 extra warmup calls, 100 measured calls: mean 129.0109 ms, P95 129.7681 ms, 7.7513 Hz.
- Identical observation arrays and seed/noise to the established eager reference. All 100 outputs satisfy atol=rtol=0.01; maximum absolute error 0.00765642. Finite 10x7 output.
- Default entrypoint only compiles sample_actions; it never imports training bootstrap or the optional layout/regional/GeGLU patches.
- No model task-success or broader-input claim. System dependency metadata conflicts are recorded rather than resolved by replacing the MUSA stack.
