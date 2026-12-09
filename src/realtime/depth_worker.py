import argparse
import pathlib
import socket
import struct
import sys
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation

try:
    from realtime.metric_calibration import DepthDisplayNormalizer
except ImportError:  # When invoked directly from src/realtime
    from metric_calibration import DepthDisplayNormalizer


MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
ZOEDEPTH_MODEL_ID = "Intel/zoedepth-nyu-kitti"
METRIC_DEPTH_FLAG = 0x80000000
PACKET_HEADER_V1 = struct.Struct("<4sIIff")
PACKET_HEADER_V2 = struct.Struct("<4sIIQddffffI")
NORM_MODE_CODES = {
    "legacy_percentile": 0,
    "raw": 1,
    "fixed_reference": 2,
    "smoothed": 3,
}


def depth_to_proximity(depth, invert=False):
    values = np.asarray(depth, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.full(values.shape, 127, dtype=np.uint8)
    low, high = np.percentile(values[finite], (2.0, 98.0))
    if high - low < 1e-6:
        return np.full(values.shape, 127, dtype=np.uint8)
    normalized = np.clip((values - low) / (high - low), 0.0, 1.0)
    if invert:
        normalized = 1.0 - normalized
    normalized[~finite] = 0.5
    return np.round(normalized * 255.0).astype(np.uint8)


def exact_send(connection, payload):
    connection.sendall(payload)


def resolve_model_config(backend, model_id=""):
    if backend == "zoedepth":
        return model_id or ZOEDEPTH_MODEL_ID, True
    if backend == "depth_anything":
        return model_id or MODEL_ID, False
    raise ValueError(f"Unknown depth model backend: {backend}")


def resolve_device(device):
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unknown inference device: {device}")


def load_depth_model(args):
    model_id, metric_depth = resolve_model_config(
        args.model_backend, args.model_id
    )
    local_files_only = not args.download_model
    processor = AutoImageProcessor.from_pretrained(
        model_id, local_files_only=local_files_only
    )
    processor.size = {"height": args.inference_size, "width": args.inference_size}
    if args.model_backend == "zoedepth":
        from transformers import ZoeDepthForDepthEstimation

        model = ZoeDepthForDepthEstimation.from_pretrained(
            model_id, local_files_only=local_files_only
        ).eval()
    else:
        model = DepthAnythingForDepthEstimation.from_pretrained(
            model_id, local_files_only=local_files_only
        ).eval()
    device = resolve_device(args.device)
    model.to(device)
    return model_id, processor, model, metric_depth, device


def _open_frame_source(args):
    if args.replay_image:
        img = cv2.imread(args.replay_image, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Cannot read replay image: {args.replay_image}")
        img = cv2.resize(img, (args.width, args.height), interpolation=cv2.INTER_AREA)

        def read_replay():
            time.sleep(1.0 / max(1.0, args.stream_fps))
            return True, img.copy()

        return read_replay, lambda: None, f"replay:{args.replay_image}"

    if args.replay_dir:
        folder = pathlib.Path(args.replay_dir)
        files = sorted(
            [p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
        )
        if not files:
            raise RuntimeError(f"No images found in replay dir: {args.replay_dir}")
        idx = {"i": 0}

        def read_dir():
            time.sleep(1.0 / max(1.0, args.stream_fps))
            p = files[idx["i"] % len(files)]
            idx["i"] += 1
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                return False, None
            return True, cv2.resize(img, (args.width, args.height), interpolation=cv2.INTER_AREA)

        return read_dir, lambda: None, f"replay_dir:{args.replay_dir}"

    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError(
            f"Cannot open camera {args.camera}. Check Windows camera privacy "
            "settings or pass --camera with a different device index."
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera.read, camera.release, f"webcam:{args.camera}"


def run_worker(args):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(1)
    print(f"Waiting for TerraVue at {args.host}:{args.port}", flush=True)

    torch.set_num_threads(max(1, min(args.threads, torch.get_num_threads())))
    torch.set_num_interop_threads(1)
    model_id, processor, model, metric_depth, device = load_depth_model(args)
    print(
        f"Loaded {model_id} on {device} at {args.inference_size}px input "
        f"(norm={args.norm_mode}, protocol={'TVF1' if args.legacy_protocol else 'TVF2'})",
        flush=True,
    )

    read_frame, release_source, source_label = _open_frame_source(args)
    normalizer = DepthDisplayNormalizer(
        mode=args.norm_mode,
        fixed_low=args.fixed_low,
        fixed_high=args.fixed_high,
        ema_alpha=args.ema_alpha,
    )
    worker_t0 = time.perf_counter()

    state = {
        "frame": None,
        "capture_ts_ms": 0.0,
        "inference_frame": None,
        "inference_capture_ts_ms": 0.0,
        "sequence": 0,
        "inference_id": 0,
        "inference_ts_ms": 0.0,
        "proximity": None,
        "raw_depth": None,
        "raw_min": 0.0,
        "raw_max": 0.0,
        "inference_ms": 0.0,
        "fps": 0.0,
        "error": None,
    }
    state_lock = threading.Lock()
    stop_event = threading.Event()

    def capture_loop():
        try:
            while not stop_event.is_set():
                ok, frame = read_frame()
                if not ok or frame is None:
                    raise RuntimeError(f"Frame source '{source_label}' stopped returning frames.")
                ts_ms = (time.perf_counter() - worker_t0) * 1000.0
                with state_lock:
                    state["frame"] = frame
                    state["capture_ts_ms"] = ts_ms
                    state["sequence"] += 1
        except Exception as error:
            with state_lock:
                state["error"] = error
            stop_event.set()

    def inference_loop():
        last_sequence = -1
        inference_times = []
        try:
            while not stop_event.is_set():
                with state_lock:
                    frame = state["frame"]
                    sequence = state["sequence"]
                    capture_ts_ms = state["capture_ts_ms"]
                    if frame is not None:
                        frame = frame.copy()
                if frame is None or sequence == last_sequence:
                    time.sleep(0.005)
                    continue
                last_sequence = sequence
                started = time.perf_counter()
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                inputs = processor(images=rgb, return_tensors="pt").to(device)
                with torch.inference_mode():
                    prediction = model(**inputs).predicted_depth
                    prediction = (
                        functional.interpolate(
                            prediction.unsqueeze(1),
                            size=(height, width),
                            mode="bicubic",
                            align_corners=False,
                        )
                        .squeeze()
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                display_depth = (
                    normalizer.smooth_raw(prediction)
                    if args.norm_mode == "smoothed"
                    else prediction
                )
                proximity, _, _ = normalizer.to_uint8(
                    display_depth, invert=args.invert_depth
                )
                finite = np.isfinite(prediction)
                raw_min = float(np.min(prediction[finite])) if finite.any() else 0.0
                raw_max = float(np.max(prediction[finite])) if finite.any() else 0.0
                elapsed = max(time.perf_counter() - started, 1e-6)
                inf_ts_ms = (time.perf_counter() - worker_t0) * 1000.0
                inference_times.append(elapsed)
                if len(inference_times) > 20:
                    inference_times.pop(0)
                with state_lock:
                    state["inference_id"] += 1
                    state["inference_ts_ms"] = inf_ts_ms
                    state["inference_frame"] = frame
                    state["inference_capture_ts_ms"] = capture_ts_ms
                    state["raw_depth"] = np.ascontiguousarray(prediction, dtype=np.float32)
                    state["raw_min"] = raw_min
                    state["raw_max"] = raw_max
                    state["proximity"] = np.ascontiguousarray(proximity, dtype=np.uint8)
                    state["inference_ms"] = elapsed * 1000.0
                    state["fps"] = 1.0 / (sum(inference_times) / len(inference_times))
        except Exception as error:
            with state_lock:
                state["error"] = error
            stop_event.set()

    try:
        connection, address = server.accept()
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"TerraVue connected from {address}", flush=True)
        capture = threading.Thread(target=capture_loop, daemon=True)
        inference = threading.Thread(target=inference_loop, daemon=True)
        capture.start()
        inference.start()
        period = 1.0 / max(1.0, args.stream_fps)
        sent_packets = 0
        norm_code = NORM_MODE_CODES.get(args.norm_mode, 0)
        stream_start = time.perf_counter()
        while not stop_event.is_set():
            if args.timeout_s > 0.0 and (time.perf_counter() - stream_start) >= args.timeout_s:
                break
            if args.max_frames > 0 and sent_packets >= args.max_frames:
                break
            started = time.perf_counter()
            with state_lock:
                inference_id = state["inference_id"]
                inference_ts_ms = state["inference_ts_ms"]
                inference_frame = state["inference_frame"]
                inference_capture_ts_ms = state["inference_capture_ts_ms"]
                frame = inference_frame if inference_id > 0 else state["frame"]
                capture_ts_ms = (
                    inference_capture_ts_ms if inference_id > 0 else state["capture_ts_ms"]
                )
                proximity = state["proximity"]
                raw_depth = state["raw_depth"]
                raw_min = state["raw_min"]
                raw_max = state["raw_max"]
                inference_ms = state["inference_ms"]
                fps = state["fps"]
                worker_error = state["error"]
            if worker_error is not None:
                raise RuntimeError(str(worker_error))
            if frame is None:
                time.sleep(0.01)
                continue
            if args.wait_first_inference and inference_id == 0:
                time.sleep(0.02)
                continue
            height, width = frame.shape[:2]
            if proximity is None:
                proximity = np.full((height, width), 127, dtype=np.uint8)
            if raw_depth is None:
                raw_depth = np.zeros((height, width), dtype=np.float32)

            if args.legacy_protocol:
                header = PACKET_HEADER_V1.pack(b"TVF1", width, height, inference_ms, fps)
                exact_send(connection, header)
                exact_send(connection, frame.tobytes(order="C"))
                exact_send(connection, proximity.tobytes(order="C"))
            else:
                header = PACKET_HEADER_V2.pack(
                    b"TVF2",
                    width,
                    height,
                    inference_id,
                    capture_ts_ms,
                    inference_ts_ms,
                    inference_ms,
                    fps,
                    raw_min,
                    raw_max,
                    norm_code | (METRIC_DEPTH_FLAG if metric_depth else 0),
                )
                exact_send(connection, header)
                exact_send(connection, frame.tobytes(order="C"))
                exact_send(connection, proximity.tobytes(order="C"))
                exact_send(connection, raw_depth.tobytes(order="C"))
            sent_packets += 1
            time.sleep(max(0.0, period - (time.perf_counter() - started)))
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        print("TerraVue disconnected.", flush=True)
    finally:
        stop_event.set()
        release_source()
        server.close()


def main():
    parser = argparse.ArgumentParser(
        description="Local webcam/replay + Depth Anything V2 relative-depth worker."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=55372)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--replay-image", default="", help="Static image replay path.")
    parser.add_argument("--replay-dir", default="", help="Directory of images for replay.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--inference-size", type=int, default=224)
    parser.add_argument(
        "--model-backend",
        choices=("depth_anything", "zoedepth"),
        default="depth_anything",
    )
    parser.add_argument("--model-id", default="")
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Allow downloading model files not already present in the Hugging Face cache.",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--stream-fps", type=float, default=12.0)
    parser.add_argument(
        "--norm-mode",
        choices=("legacy_percentile", "raw", "fixed_reference", "smoothed"),
        default="fixed_reference",
    )
    parser.add_argument("--fixed-low", type=float, default=0.0)
    parser.add_argument("--fixed-high", type=float, default=5.0)
    parser.add_argument("--ema-alpha", type=float, default=0.25)
    parser.add_argument("--legacy-protocol", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--timeout-s", type=float, default=0.0)
    parser.add_argument("--wait-first-inference", action="store_true")
    parser.add_argument(
        "--invert-depth",
        action="store_true",
        help="Invert relative proximity if the model polarity does not match the scene.",
    )
    args = parser.parse_args()
    if args.legacy_protocol and args.model_backend == "zoedepth":
        parser.error("ZoeDepth requires TVF2 to identify metric-depth predictions.")
    if args.port < 1 or args.port > 65535:
        parser.error("--port must be in [1, 65535]")
    if args.inference_size < 112 or args.inference_size > 518:
        parser.error("--inference-size must be between 112 and 518")
    try:
        run_worker(args)
    except KeyboardInterrupt:
        print("Depth worker stopped.", flush=True)
    except Exception as error:
        print(f"Depth worker error: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
