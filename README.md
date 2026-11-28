# Camera Presence

Camera Presence is a local RTSP person detector for the Google Coral USB Edge
TPU. By default it samples the stream at three frames per second and prints one
status line per second. Frames are processed in memory and are not saved.

## Supported models

Both models are COCO object detectors in quantized TensorFlow Lite format,
precompiled for the Edge TPU. They are downloaded from a pinned Google Coral
`test_data` revision and verified against a SHA-256 checksum.

- **`ssd-mobilenet-v2` (default):** SSD MobileNet V2 COCO quantized; input
  300×300 RGB. File: `ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite`.
- **`mobiledet`:** SSDLite MobileDet COCO QAT; input 320×320 RGB. File:
  `ssdlite_mobiledet_coco_qat_postprocess_edgetpu.tflite`.

Both supported models' label maps list `person` first, so the implementation
filters for COCO class ID 0. A different model whose label map puts `background`
at index 0 may assign `person` to ID 1 instead.

Coral's published COCO comparison reports higher mAP for MobileDet than SSD
MobileNet V2 (32.8% vs. 25.7%), with similar Edge TPU latency (8.0 ms vs.
7.4 ms). SSD MobileNet V2 is the default; select MobileDet with
`--model mobiledet`.

## How detection works

1. FFmpeg opens the RTSP stream once using TCP and samples it at `--fps`
   (default 3 frames/second). It resizes each frame while preserving aspect
   ratio, pads it to the chosen model's input size, and converts it to RGB.
2. Each frame is passed to the selected quantized TFLite model on the Coral.
   Person detections below the **0.50 initial trigger** are excluded from
   tracking. Detections at or above the trigger are associated across adjacent
   frames using bounding-box overlap (IoU ≥ 0.30).
3. A person track is confirmed as **Yes** when the median person score across
   the last 2 or 3 matched frames reaches the **0.60 confirmation threshold**.
   The default is 3 frames; use `--confirm-frames 2` for a faster, less strict
   confirmation. A triggered but unconfirmed track reports **Pending**. If no
   person track is above the trigger, the result is **No**.
4. The tool prints the state once per second by default. The displayed
   probability is the maximum raw person score in that reporting interval,
   including scores below the tracking trigger. Thus a No result can show a
   nonzero probability such as 0.07; those low scores are diagnostic only and do
   not start or continue a track. Scores are not calibrated probabilities.

The model evaluates individual frames; object association and multi-frame
confirmation are implemented by the tool. The Coral USB Accelerator runs
inference; FFmpeg and the host computer handle stream capture, resizing, and
tracking.

## Setup

This project targets the machine's Python 3.9 Intel/macOS setup.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade 'pip<25'
.venv/bin/python -m pip install -r requirements.txt
```

FFmpeg must be on `PATH`, and the Coral Edge TPU runtime must be installed and
able to load its `libusb` dependency.

## Run

The RTSP URL is required as the **first argument**. Running the script without
arguments displays help.

```sh
.venv/bin/python camera_presence.py '<RTSP_URL>'
```

The default call uses SSD MobileNet V2, a 0.50 trigger, a 0.60 confirmation
threshold, three-frame confirmation, and one output per second. To tune the
thresholds or try MobileDet:

```sh
.venv/bin/python camera_presence.py '<RTSP_URL>' \
  --trigger-threshold 0.5 --confirmation-threshold 0.6 --confirm-frames 3

.venv/bin/python camera_presence.py '<RTSP_URL>' --model mobiledet
```

`--threshold` is retained as an alias for `--confirmation-threshold`.

Options:

- `--model ssd-mobilenet-v2|mobiledet`: choose the detector (SSD MobileNet V2
  is the default).
- `--trigger-threshold 0.50`: discard lower-scoring person detections from
  tracking.
- `--confirmation-threshold 0.60` (or `--threshold 0.60`): median score needed
  to confirm Yes.
- `--confirm-frames 3`: require 2 or 3 consecutive matched frames (default 3).
- `--fps 3`: video sampling rate.
- `--report-interval 1`: seconds between output lines.
- `--timeout 20`: seconds to wait for a frame before failing.
- `--max-frames 9`: stop after a limited number of sampled frames for a short
  test.
