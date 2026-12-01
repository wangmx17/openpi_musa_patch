# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0.
# Adapted from LeRobot v0.6.1 video_utils.py (7e241bd630a3719a56157a497ce5d08f244784f1).
# https://www.apache.org/licenses/LICENSE-2.0
"""Direct PyAV RGB decoder for LeRobot v0.4.3; no TorchVision VideoReader."""
import logging
import math
import av
import torch


def decode_video_frames_pyav(video_path, timestamps, tolerance_s, backend="pyav", log_loaded_timestamps=False):
    if backend != "pyav":
        raise ValueError(f"This adapter only supports pyav, got {backend}")
    if not timestamps or not all(math.isfinite(t) for t in timestamps):
        raise ValueError("timestamps must be nonempty and finite")
    if not math.isfinite(tolerance_s) or tolerance_s <= 0:
        raise ValueError("tolerance_s must be finite and positive")
    from lerobot.datasets.video_utils import FrameTimestampError
    first_ts, last_ts = min(timestamps), max(timestamps)
    frames, pts = [], []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        # Seek before the query, then decode forward across keyframe boundaries.
        container.seek(round(first_ts / stream.time_base) - 1,
                       backward=True, any_frame=False, stream=stream)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            timestamp = float(frame.pts * stream.time_base)
            if log_loaded_timestamps:
                logging.info("frame loaded at timestamp=%.4f", timestamp)
            frames.append(torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1).contiguous())
            pts.append(timestamp)
            if timestamp >= last_ts:
                break
    if not frames:
        raise FrameTimestampError(f"No decoded frames for {video_path}: {timestamps}")
    query_ts, loaded_ts = torch.tensor(timestamps), torch.tensor(pts)
    distances = torch.cdist(query_ts[:, None], loaded_ts[:, None], p=1)
    nearest, indices = distances.min(1)
    if not (nearest < tolerance_s).all():
        raise FrameTimestampError(f"Timestamp tolerance exceeded: distances={nearest.tolist()}, tolerance={tolerance_s}, video={video_path}")
    result = torch.stack([frames[i] for i in indices]).to(torch.float32) / 255
    if log_loaded_timestamps:
        logging.info("selected timestamps=%s", loaded_ts[indices].tolist())
    return result


def apply():
    from lerobot.datasets import video_utils
    # The dispatcher reads this module global at call time, including when
    # LeRobotDataset imported the dispatcher before this adapter was enabled.
    original = video_utils.decode_video_frames_torchvision
    if getattr(original, "_pi05_pyav", False):
        return
    def dispatch(video_path, timestamps, tolerance_s, backend="pyav", log_loaded_timestamps=False):
        if backend == "pyav":
            return decode_video_frames_pyav(video_path, timestamps, tolerance_s, backend, log_loaded_timestamps)
        return original(video_path, timestamps, tolerance_s, backend, log_loaded_timestamps)
    dispatch._pi05_pyav = True
    video_utils.decode_video_frames_torchvision = dispatch
