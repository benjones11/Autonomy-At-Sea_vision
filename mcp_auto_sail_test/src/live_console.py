"""Offline operator console. One camera owner, one inference worker, many viewers."""
import argparse
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify, render_template
from ultralytics import YOLO

from camera import FFmpegCamera

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best.pt"


class LivePerception:
    def __init__(self, camera, model_factory, device):
        self.camera = camera
        self.model_factory = model_factory
        self.device = device
        self.cv = threading.Condition()
        self.stop_event = threading.Event()
        self.latest = None
        self.capture_seq = 0
        self.processed_seq = 0
        self.processed = 0
        self.raw_jpeg = None
        self.annotated_jpeg = None
        self.state = "Starting"
        self.error = None
        self.last_output = None
        self.latency_ms = None
        self.fps = None
        self.outputs = deque(maxlen=30)
        self.detections = []
        self.events = deque(maxlen=20)
        self.threads = []

    def event(self, message):
        with self.cv:
            self.events.appendleft({"time": datetime.now().strftime("%H:%M:%S"),
                                    "message": str(message)})

    def fail(self, exc):
        with self.cv:
            self.state = "Error"
            self.error = str(exc)
            self.event(exc)
            self.stop_event.set()
            self.cv.notify_all()

    def start(self):
        self.event("Starting local camera and YOLO workers")
        self.threads = [
            threading.Thread(target=self.capture, name="capture", daemon=True),
            threading.Thread(target=self.infer, name="inference", daemon=True),
        ]
        for worker in self.threads:
            worker.start()

    def capture(self):
        try:
            self.camera.connect()
            self.event("USB camera process started")
            while not self.stop_event.is_set():
                frame = self.camera.read_frame()
                if frame is None:
                    if not self.stop_event.is_set():
                        self.fail("Camera returned no frame")
                    break
                with self.cv:
                    self.capture_seq += 1
                    self.latest = (self.capture_seq, frame, time.monotonic())
                    self.cv.notify_all()
        except Exception as exc:
            if not self.stop_event.is_set():
                self.fail(exc)
        finally:
            try:
                self.camera.disconnect()
            except Exception as exc:
                if not self.stop_event.is_set():
                    self.fail(exc)

    def infer(self):
        try:
            model = self.model_factory()
            self.event("YOLO model loaded on " + self.device)
            seen = 0
            while not self.stop_event.is_set():
                with self.cv:
                    self.cv.wait_for(lambda: self.stop_event.is_set() or self.capture_seq > seen)
                    if self.stop_event.is_set():
                        break
                    seen, frame, captured = self.latest
                start = time.perf_counter()
                result = model.predict(frame, conf=0.5, device=self.device, verbose=False)[0]
                latency = (time.perf_counter() - start) * 1000
                annotated = result.plot()
                detections = []
                if result.boxes is not None:
                    for cls, conf in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
                        detections.append({"name": str(result.names[int(cls)]), "confidence": round(conf, 3)})
                ok_raw, raw = cv2.imencode(".jpg", frame)
                ok_annotated, overlay = cv2.imencode(".jpg", annotated)
                if not (ok_raw and ok_annotated):
                    continue
                with self.cv:
                    if self.state != "Live":
                        self.event("First annotated frame ready")
                    self.state = "Live"
                    self.processed += 1
                    self.processed_seq = seen
                    self.raw_jpeg = raw.tobytes()
                    self.annotated_jpeg = overlay.tobytes()
                    self.last_output = time.monotonic()
                    self.outputs.append(self.last_output)
                    self.fps = ((len(self.outputs) - 1) / (self.outputs[-1] - self.outputs[0])
                                if len(self.outputs) > 1 and self.outputs[-1] > self.outputs[0] else None)
                    self.latency_ms = round(latency, 1)
                    self.detections = detections
                    self.cv.notify_all()
        except Exception as exc:
            if not self.stop_event.is_set():
                self.fail(exc)

    def status(self):
        with self.cv:
            age = (time.monotonic() - self.last_output) if self.last_output is not None else None
            state = self.state
            if state == "Live" and age is not None and age > 3:
                state = "Stale"
            return {"state": state, "error": self.error, "device": self.device,
                    "capture_frames": self.capture_seq, "processed_frames": self.processed,
                    "latency_ms": self.latency_ms, "fps": round(self.fps, 1) if self.fps is not None else None,
                    "last_frame_age_s": round(age, 1) if age is not None else None,
                    "detections": list(self.detections), "events": list(self.events)}

    def stream(self, kind):
        previous = 0
        while not self.stop_event.is_set():
            with self.cv:
                ready = self.cv.wait_for(lambda: self.stop_event.is_set() or self.processed_seq > previous, timeout=5)
                if self.stop_event.is_set():
                    return
                if not ready:
                    continue
                previous = self.processed_seq
                data = self.raw_jpeg if kind == "raw" else self.annotated_jpeg
            if data:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"

    def stop(self):
        self.stop_event.set()
        with self.cv:
            self.cv.notify_all()
        # Interrupt a pending raw-frame read, then let the capture owner clean up.
        process = self.camera.process
        if process is not None and process.poll() is None:
            process.terminate()
        for worker in self.threads:
            worker.join(timeout=3)


def create_app(engine):
    app = Flask(__name__)

    @app.get("/")
    def dashboard():
        return render_template("live_console.html")

    @app.get("/api/live_status")
    def status():
        response = jsonify(engine.status())
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/stream/<kind>")
    def stream(kind):
        if kind not in ("raw", "annotated"):
            return "Unknown stream", 404
        return Response(engine.stream(kind),
                        mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store"})

    @app.get("/snapshot")
    def snapshot():
        with engine.cv:
            data = engine.annotated_jpeg
        if data is None:
            return "No frame available", 503
        return Response(data, mimetype="image/jpeg", headers={
            "Content-Disposition": 'attachment; filename="maritime-frame.jpg"',
            "Cache-Control": "no-store"
        })

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True, help="See3CAM USB serial")
    parser.add_argument("--device", default="mps", help="PyTorch inference device")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    engine = LivePerception(FFmpegCamera(args.serial), lambda: YOLO(str(MODEL_PATH)), args.device)
    app = create_app(engine)
    engine.start()
    try:
        app.run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
