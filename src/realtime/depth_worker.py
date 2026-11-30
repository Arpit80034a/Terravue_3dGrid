import argparse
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


MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
PACKET_HEADER = struct.Struct("<4sIIff")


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


def run_worker(args):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(1)
    print(f"Waiting for TerraVue at {args.host}:{args.port}", flush=True)

    torch.set_num_threads(max(1, min(args.threads, torch.get_num_threads())))
    torch.set_num_interop_threads(1)
    processor = AutoImageProcessor.from_pretrained(
        MODEL_ID, local_files_only=True)
    processor.size = {"height": args.inference_size,
                      "width": args.inference_size}
    model = DepthAnythingForDepthEstimation.from_pretrained(
        MODEL_ID, local_files_only=True).eval()
    print(f"Loaded {MODEL_ID} on CPU at {args.inference_size}px input",
          flush=True)

    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError(
            f"Cannot open camera {args.camera}. Check Windows camera privacy "
            "settings or pass --camera with a different device index.")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    state = {
        "frame": None,
        "sequence": 0,
        "proximity": None,
        "inference_ms": 0.0,
        "fps": 0.0,
        "error": None,
    }
    state_lock = threading.Lock()
    stop_event = threading.Event()

    def capture_loop():
        try:
            while not stop_event.is_set():
                ok, frame = camera.read()
                if not ok or frame is None:
                    raise RuntimeError("The camera stopped returning frames.")
                with state_lock:
                    state["frame"] = frame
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
                    if frame is not None:
                        frame = frame.copy()
                if frame is None or sequence == last_sequence:
                    time.sleep(0.005)
                    continue
                last_sequence = sequence
                started = time.perf_counter()
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                inputs = processor(images=rgb, return_tensors="pt")
                with torch.inference_mode():
                    prediction = model(**inputs).predicted_depth
                    prediction = functional.interpolate(
                        prediction.unsqueeze(1),
                        size=(height, width),
                        mode="bicubic",
                        align_corners=False).squeeze().cpu().numpy()
                proximity = depth_to_proximity(
                    prediction, args.invert_depth)
                elapsed = max(time.perf_counter() - started, 1e-6)
                inference_times.append(elapsed)
                if len(inference_times) > 20:
                    inference_times.pop(0)
                with state_lock:
                    state["proximity"] = proximity
                    state["inference_ms"] = elapsed * 1000.0
                    state["fps"] = 1.0 / (
                        sum(inference_times) / len(inference_times))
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
        while not stop_event.is_set():
            started = time.perf_counter()
            with state_lock:
                frame = state["frame"]
                proximity = state["proximity"]
                inference_ms = state["inference_ms"]
                fps = state["fps"]
                worker_error = state["error"]
            if worker_error is not None:
                raise RuntimeError(str(worker_error))
            if frame is None:
                time.sleep(0.01)
                continue
            height, width = frame.shape[:2]
            if proximity is None:
                proximity = np.full((height, width), 127, dtype=np.uint8)
            header = PACKET_HEADER.pack(
                b"TVF1", width, height, inference_ms, fps)
            exact_send(connection, header)
            exact_send(connection, frame.tobytes(order="C"))
            exact_send(connection, proximity.tobytes(order="C"))
            time.sleep(max(0.0, period - (time.perf_counter() - started)))
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        print("TerraVue disconnected.", flush=True)
    finally:
        stop_event.set()
        camera.release()
        server.close()


def main():
    parser = argparse.ArgumentParser(
        description="Local webcam + Depth Anything V2 relative-depth worker.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=55372)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--inference-size", type=int, default=224)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--stream-fps", type=float, default=12.0)
    parser.add_argument("--invert-depth", action="store_true",
                        help="Invert relative proximity if the model polarity "
                             "does not match the scene.")
    args = parser.parse_args()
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
