#!/usr/bin/env python3
"""Continuously detect people in an RTSP stream using a Coral Edge TPU.

Pass the RTSP URL as the first argument. Frames are processed in memory and
are not saved.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import select
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from urllib.parse import urlsplit

MODEL_COMMIT = "104342d2d3480b3e66203073dac24f4e2dbb4c41"
MODEL_CATALOG = {
    "ssd-mobilenet-v2": {
        "file": "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite",
        "sha256": "b94e2d58222c32f31062c7604e10488e2aba9259ab77462039476a3ba4597fef",
    },
    "mobiledet": {
        "file": "ssdlite_mobiledet_coco_qat_postprocess_edgetpu.tflite",
        "sha256": "b69e508ef2a670e06b80bd3e5559a827d5cd8d557c95d5e332cbf1d31d434a2e",
    },
}
DEFAULT_MODEL = "ssd-mobilenet-v2"
PERSON_CLASS_ID = 0  # Both selected COCO label maps list person first (ID 0).
DEFAULT_TRIGGER_THRESHOLD = 0.50
DEFAULT_CONFIRMATION_THRESHOLD = 0.60
DEFAULT_CONFIRM_FRAMES = 3
DEFAULT_FPS = 3.0
DEFAULT_REPORT_INTERVAL = 1.0
TRACK_IOU_THRESHOLD = 0.30


class ToolError(Exception):
    """An expected, user-actionable error."""


def get_stream_url(supplied_url: str) -> str:
    """Validate and return the RTSP URL supplied as the first argument."""
    value = supplied_url.strip()
    parts = urlsplit(value)
    if parts.scheme.lower() not in ("rtsp", "rtsps") or not parts.netloc:
        raise ToolError("The supplied stream address must be an RTSP or RTSPS URL.")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(model_key: str) -> Path:
    """Download a pinned, precompiled Coral model and verify its checksum."""
    model = MODEL_CATALOG[model_key]
    model_name = model["file"]
    expected_sha256 = model["sha256"]
    model_path = Path(__file__).resolve().parent / "models" / model_name
    model_path.parent.mkdir(parents=True, exist_ok=True)

    if model_path.exists():
        if _sha256_file(model_path) != expected_sha256:
            raise ToolError(
                "The cached model failed its integrity check. Remove the model "
                "file and run the tool again to download a clean copy."
            )
        return model_path

    temporary_path = model_path.with_suffix(model_path.suffix + ".part")
    digest = hashlib.sha256()
    model_url = (
        "https://raw.githubusercontent.com/google-coral/test_data/"
        f"{MODEL_COMMIT}/{model_name}"
    )
    try:
        request = urllib.request.Request(
            model_url, headers={"User-Agent": "camera-presence/1.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            with temporary_path.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    output.write(chunk)
        if digest.hexdigest() != expected_sha256:
            raise ToolError("The downloaded model failed its integrity check.")
        temporary_path.replace(model_path)
    except ToolError:
        temporary_path.unlink(missing_ok=True)
        raise
    except (OSError, urllib.error.URLError):
        temporary_path.unlink(missing_ok=True)
        raise ToolError(
            "Could not download the person-detection model. Check the internet "
            "connection and try again."
        ) from None

    return model_path


def load_edge_tpu(model_path: Path):
    """Load PyCoral and initialize the model on the attached USB accelerator."""
    try:
        from pycoral.adapters import common, detect
        from pycoral.utils.edgetpu import make_interpreter
        from tflite_runtime.interpreter import load_delegate
    except (ImportError, OSError) as exc:
        if "libusb" in str(exc).lower():
            raise ToolError(
                "The Coral runtime cannot load because its libusb library is "
                "missing. Reinstall the official Coral macOS runtime (with "
                "MacPorts or Homebrew available) to install/link libusb."
            ) from None
        raise ToolError(
            "Could not load PyCoral or the Edge TPU runtime. Install the project "
            "requirements and verify the Coral runtime."
        ) from None

    delegate = None
    if sys.platform == "darwin":
        runtime_library = next(
            (
                path
                for path in (
                    Path("/usr/local/lib/libedgetpu.1.dylib"),
                    Path("/opt/local/lib/libedgetpu.1.dylib"),
                )
                if path.is_file()
            ),
            None,
        )
        if runtime_library is None:
            raise ToolError("Could not find the installed macOS Edge TPU runtime.")
        try:
            # Use an absolute path: recent macOS releases don't search /usr/local/lib
            # when PyCoral asks dyld to load the bare library name.
            delegate = load_delegate(str(runtime_library), {})
        except Exception:
            raise ToolError(
                "Could not load the Edge TPU delegate. Check the runtime and "
                "USB connection."
            ) from None

    try:
        if delegate is None:
            interpreter = make_interpreter(str(model_path))
        else:
            interpreter = make_interpreter(str(model_path), delegate=delegate)
        interpreter.allocate_tensors()
    except Exception:
        raise ToolError(
            "Could not initialize the Edge TPU model. Check that the Coral is "
            "connected and its runtime is installed correctly."
        ) from None

    return interpreter, common, detect


def start_video(url: str, width: int, height: int, fps: float) -> subprocess.Popen:
    """Start one persistent FFmpeg process producing RGB frames at the target FPS."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ToolError("FFmpeg is required but was not found on PATH.")

    video_filter = (
        f"fps={fps:g},"
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=bilinear,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black"
    )
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-rtsp_transport",
        "tcp",
        "-i",
        url,
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        video_filter,
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    try:
        return subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
    except OSError:
        raise ToolError("Could not start FFmpeg to read the RTSP stream.") from None


def read_frame(process: subprocess.Popen, frame_size: int, timeout: int):
    """Read exactly one raw RGB frame from FFmpeg, with a per-frame timeout."""
    if process.stdout is None:
        raise ToolError("FFmpeg did not provide a video output stream.")

    deadline = time.monotonic() + timeout
    frame = bytearray()
    try:
        while len(frame) < frame_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ToolError("Timed out waiting for a video frame.")
            readable, _, _ = select.select([process.stdout], [], [], remaining)
            if not readable:
                raise ToolError("Timed out waiting for a video frame.")
            chunk = os.read(process.stdout.fileno(), frame_size - len(frame))
            if not chunk:
                if not frame:
                    return None
                raise ToolError("The video stream ended in the middle of a frame.")
            frame.extend(chunk)
    except OSError:
        raise ToolError("The FFmpeg video stream stopped unexpectedly.") from None
    return bytes(frame)


def stop_video(process: subprocess.Popen) -> None:
    """Stop FFmpeg cleanly, including when the user presses Ctrl+C."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    if process.stdout is not None:
        process.stdout.close()


def person_detections(
    frame_data: bytes,
    interpreter,
    common,
    detect,
    trigger_threshold: float,
):
    """Return trigger-qualified person detections and raw max person score."""
    try:
        import numpy as np
    except ImportError:
        raise ToolError(
            "NumPy is missing. Install the project requirements."
        ) from None

    try:
        width, height = common.input_size(interpreter)
        image = np.frombuffer(frame_data, dtype=np.uint8).reshape(height, width, 3)
        common.set_input(interpreter, image)
        interpreter.invoke()
        objects = detect.get_objects(interpreter, score_threshold=0.0)
    except Exception:
        raise ToolError("Could not run person inference on the Coral.") from None

    persons = [
        obj
        for obj in objects
        if obj.id == PERSON_CLASS_ID and math.isfinite(float(obj.score))
    ]
    raw_score = min(
        1.0, max(0.0, max((float(obj.score) for obj in persons), default=0.0))
    )
    triggered = [obj for obj in persons if float(obj.score) >= trigger_threshold]
    return triggered, raw_score


def box_iou(first, second) -> float:
    """Return intersection-over-union for two Coral bounding boxes."""
    width = max(0, min(first.xmax, second.xmax) - max(first.xmin, second.xmin))
    height = max(0, min(first.ymax, second.ymax) - max(first.ymin, second.ymin))
    intersection = width * height
    first_area = max(0, first.width) * max(0, first.height)
    second_area = max(0, second.width) * max(0, second.height)
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


class PersonTrack:
    """Track one person across adjacent sampled frames."""

    def __init__(self, detection, confirm_frames: int, confirm_threshold: float):
        self.bbox = detection.bbox
        self.scores = deque([float(detection.score)], maxlen=confirm_frames)
        self.confirm_threshold = confirm_threshold
        self.confirmed_score = None

    def update(self, detection) -> None:
        self.bbox = detection.bbox
        self.scores.append(float(detection.score))
        if len(self.scores) == self.scores.maxlen:
            median_score = statistics.median(self.scores)
            if median_score >= self.confirm_threshold:
                self.confirmed_score = median_score

    @property
    def confirmed(self) -> bool:
        return self.confirmed_score is not None

    @property
    def score(self) -> float:
        if self.confirmed:
            return self.confirmed_score
        return statistics.median(self.scores)


def update_person_tracks(
    tracks: list[PersonTrack],
    detections,
    confirm_frames: int,
    confirm_threshold: float,
):
    """Associate detections by box overlap; unmatched tracks expire this frame."""
    matches = []
    for track_index, track in enumerate(tracks):
        for detection_index, detection in enumerate(detections):
            overlap = box_iou(track.bbox, detection.bbox)
            if overlap >= TRACK_IOU_THRESHOLD:
                matches.append((overlap, track_index, detection_index))
    matches.sort(reverse=True)

    used_tracks = set()
    used_detections = set()
    next_tracks = []
    for _, track_index, detection_index in matches:
        if track_index in used_tracks or detection_index in used_detections:
            continue
        track = tracks[track_index]
        track.update(detections[detection_index])
        next_tracks.append(track)
        used_tracks.add(track_index)
        used_detections.add(detection_index)

    for detection_index, detection in enumerate(detections):
        if detection_index not in used_detections:
            next_tracks.append(
                PersonTrack(detection, confirm_frames, confirm_threshold)
            )
    return next_tracks


def emit_result(
    tracks: list[PersonTrack], interval_person_scores: list[float]
) -> None:
    """Print state and raw maximum person score for the reporting interval."""
    if any(track.confirmed for track in tracks):
        answer = "Yes"
    elif tracks:
        answer = "Pending"
    else:
        answer = "No"
    probability = max(interval_person_scores, default=0.0)
    print(f"Person detected: {answer}, probability {probability:.2f}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Camera Presence: detect people in an RTSP stream using Coral."
    )
    parser.add_argument(
        "url",
        help="RTSP URL to read",
    )
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_CATALOG),
        default=DEFAULT_MODEL,
        help=(
            "SSD MobileNet V2 COCO quantized (default) or SSDLite MobileDet "
            "COCO QAT"
        ),
    )
    parser.add_argument(
        "--trigger-threshold",
        type=float,
        default=DEFAULT_TRIGGER_THRESHOLD,
        help="ignore detections below this score (default: 0.50)",
    )
    parser.add_argument(
        "--confirmation-threshold",
        "--threshold",
        dest="confirmation_threshold",
        type=float,
        default=DEFAULT_CONFIRMATION_THRESHOLD,
        help="median score required to confirm Yes (default: 0.60; --threshold alias)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help=f"video sampling rate (default: {DEFAULT_FPS:g} frames/second)",
    )
    parser.add_argument(
        "--report-interval",
        type=float,
        default=DEFAULT_REPORT_INTERVAL,
        help="seconds between results (default: 1)",
    )
    parser.add_argument(
        "--confirm-frames",
        type=int,
        choices=(2, 3),
        default=DEFAULT_CONFIRM_FRAMES,
        help="consecutive matched frames needed to confirm Yes (default: 3)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=20,
        help="seconds to wait for each frame before failing (default: 20)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="stop after this many samples; 0 runs until Ctrl+C (default: 0)",
    )
    if len(sys.argv) == 1:
        parser.print_help()
        return 0
    args = parser.parse_args()

    if not 0.0 <= args.trigger_threshold <= 1.0:
        parser.error("--trigger-threshold must be between 0 and 1")
    if not 0.0 <= args.confirmation_threshold <= 1.0:
        parser.error("--confirmation-threshold must be between 0 and 1")
    if args.confirmation_threshold < args.trigger_threshold:
        parser.error("--confirmation-threshold must be at least --trigger-threshold")
    if not 0.0 < args.fps <= 30.0:
        parser.error("--fps must be greater than 0 and at most 30")
    if args.report_interval <= 0:
        parser.error("--report-interval must be greater than 0")
    if args.timeout < 1:
        parser.error("--timeout must be at least 1 second")
    if args.max_frames < 0:
        parser.error("--max-frames cannot be negative")

    process = None
    try:
        model_path = ensure_model(args.model)
        interpreter, common, detect = load_edge_tpu(model_path)
        stream_url = get_stream_url(args.url)
        width, height = common.input_size(interpreter)
        process = start_video(stream_url, width, height, args.fps)
        frame_size = width * height * 3
        tracks = []
        interval_person_scores = []
        frame_number = 0
        frames_since_report = 0
        next_report = None

        while not args.max_frames or frame_number < args.max_frames:
            frame_data = read_frame(process, frame_size, args.timeout)
            if frame_data is None:
                raise ToolError("The RTSP video stream ended or FFmpeg stopped.")

            detections, raw_person_score = person_detections(
                frame_data,
                interpreter,
                common,
                detect,
                args.trigger_threshold,
            )
            interval_person_scores.append(raw_person_score)
            tracks = update_person_tracks(
                tracks,
                detections,
                args.confirm_frames,
                args.confirmation_threshold,
            )
            frame_number += 1
            frames_since_report += 1
            now = time.monotonic()
            if next_report is None:
                # Start the reporting clock at the first decoded frame, not while
                # FFmpeg is still connecting to the camera.
                next_report = now + args.report_interval
            elif now >= next_report:
                emit_result(tracks, interval_person_scores)
                interval_person_scores.clear()
                frames_since_report = 0
                next_report = now + args.report_interval

        # When --max-frames is used, report the final partial interval too.
        if frames_since_report:
            emit_result(tracks, interval_person_scores)

    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 0
    except ToolError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    finally:
        if process is not None:
            stop_video(process)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
