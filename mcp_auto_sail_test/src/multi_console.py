"""Offline multi-model research console; original live_console.py remains unchanged."""
import argparse
import base64
import multiprocessing as mp
import threading
import signal
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, render_template, Response
from perception_workers import run_model

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
MODELS = {"yolo": (15, .50), "tracking": (10, .25), "rfdetr": (5, .25), "unet": (.5, .50)}


class VideoSource:
    """Paced recording playback for repeatable offline integration tests."""
    def __init__(self, path):
        self.path = path
        self.cap = None
        self.period = 1 / 15

    def connect(self):
        import cv2
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.path}")
        self.period = 1 / max(1, self.cap.get(cv2.CAP_PROP_FPS) or 15)
        self.next_time = time.monotonic()

    def read_frame(self):
        import cv2
        time.sleep(max(0, self.next_time-time.monotonic()))
        ok, frame = self.cap.read()
        self.next_time += self.period
        return cv2.resize(frame, (640, 360)) if ok else None

    def disconnect(self):
        if self.cap is not None:
            self.cap.release()


class MultiPerception:
    def __init__(self, source, repo, device="mps", video=False):
        self.source, self.repo, self.device, self.video = source, str(repo), device, video
        self.cv = threading.Condition()
        self.stop_event = threading.Event()
        self.latest = None
        self.capture_count = 0
        self.camera_state = "Starting"
        self.camera_error = None
        self.events = deque(maxlen=30)
        self.models = {name: dict(state="Starting", error=None, processed=0, result=None,
                                  output_times=deque(maxlen=25), rate=rate, threshold=threshold)
                       for name, (rate, threshold) in MODELS.items()}
        self.threads = []
        self.processes = []
        self.ctx = mp.get_context("spawn")

    def event(self, text):
        with self.cv:
            self.events.appendleft({"time": datetime.now().strftime("%H:%M:%S"), "message": text})

    def start(self):
        # Spawn children before starting capture so each process owns its model.
        for name, (rate, threshold) in MODELS.items():
            i, o = self.ctx.Queue(maxsize=1), self.ctx.Queue(maxsize=2)
            process = self.ctx.Process(target=run_model, args=(name, self.repo,
                self.device if name in ("yolo", "tracking") else "cpu", threshold, i, o), daemon=True)
            process.start()
            self.processes.append((process, i, o))
            self.threads.append(threading.Thread(target=self.worker_loop, args=(name, process, i, o), daemon=True))
        self.threads.append(threading.Thread(target=self.capture, daemon=True))
        for t in self.threads:
            t.start()

    def capture(self):
        try:
            if self.video:
                # Start a finite recording only after startup completes (or times out).
                with self.cv:
                    self.cv.wait_for(lambda: self.stop_event.is_set() or all(
                        m["state"] != "Starting" for m in self.models.values()), timeout=92)
                if self.stop_event.is_set(): return
            self.source.connect()
            self.event("Camera source connected" if not self.video else "Recorded source opened")
            while not self.stop_event.is_set():
                frame = self.source.read_frame()
                if frame is None:
                    with self.cv:
                        self.camera_state = "Ended" if self.video else "Error"
                        self.camera_error = None if self.video else "Camera returned no frame"
                        self.cv.notify_all()
                    self.event("Source ended" if self.video else "Camera returned no frame")
                    break
                with self.cv:
                    self.capture_count += 1
                    self.latest = (self.capture_count, time.monotonic(), frame)
                    self.camera_state = "Live"
                    self.cv.notify_all()
        except Exception as exc:
            with self.cv:
                self.camera_state, self.camera_error = "Error", str(exc)
                self.cv.notify_all()
            self.event(f"Source error: {exc}")
        finally:
            self.source.disconnect()

    def worker_loop(self, name, process, incoming, outgoing):
        import queue
        record = self.models[name]
        def receive(timeout):
            deadline = time.monotonic() + timeout
            while not self.stop_event.is_set():
                if not process.is_alive():
                    try:
                        return outgoing.get_nowait()
                    except queue.Empty:
                        raise RuntimeError(f"Worker exited ({process.exitcode})")
                try:
                    return outgoing.get(timeout=.25)
                except queue.Empty:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"{name} exceeded {timeout}s timeout")
            return "stop", None
        try:
            kind, value = receive(90)
            if kind == "stop": return
            if kind != "ready": raise RuntimeError(value)
            with self.cv:
                record["state"] = "Ready"
                self.cv.notify_all()
            self.event(f"{name} model loaded")
            last_id, next_due = 0, 0
            while not self.stop_event.is_set():
                with self.cv:
                    self.cv.wait_for(lambda: self.stop_event.is_set() or (
                        self.latest is not None and self.latest[0] > last_id), timeout=.5)
                    if self.stop_event.is_set(): break
                    if self.latest is None or self.latest[0] <= last_id: continue
                if self.stop_event.wait(max(0, next_due-time.monotonic())): break
                with self.cv:
                    packet = self.latest
                    if packet is None or packet[0] <= last_id: continue
                    last_id = packet[0]
                    if self.camera_state != "Live": continue
                    if time.monotonic()-packet[1] > 3: continue
                    record["state"] = "Running"
                # No queue backlog: send only after previous result finished.
                next_due = time.monotonic() + 1/record["rate"]
                incoming.put(packet, timeout=1)
                kind, value = receive(30)
                if kind == "stop": break
                if kind != "result": raise RuntimeError(value)
                with self.cv:
                    record["processed"] += 1
                    value["completed"] = time.monotonic()
                    record["result"] = value
                    record["output_times"].append(value["completed"])
                    record["state"] = "Live"
                    self.cv.notify_all()
        except Exception as exc:
            with self.cv:
                record["state"], record["error"] = "Error", str(exc)
                self.cv.notify_all()
            self.event(f"{name} error: {exc}")
            if process.is_alive(): process.terminate()

    def status(self, images=False):
        import copy
        now = time.monotonic()
        with self.cv:
            camera_age = now-self.latest[1] if self.latest else None
            camera_state = self.camera_state
            if camera_state == "Live" and camera_age is not None and camera_age > 3:
                camera_state = "Stale"
            raw = self.latest
            models = {}
            for name, m in self.models.items():
                r = m["result"]
                t = m["output_times"]
                age = now-r["captured"] if r else None
                state = m["state"]
                if r and state in ("Live","Running") and (age > max(3, 3/m["rate"]) or camera_state != "Live"):
                    state = "Stale"
                data = dict(state=state, error=m["error"], processed=m["processed"],
                            target_fps=m["rate"], threshold=m["threshold"],
                            device=self.device if name in ("yolo","tracking") else "cpu",
                            fps=round((len(t)-1)/(t[-1]-t[0]),2) if len(t)>1 and t[-1]>t[0] else None,
                            frame_id=r["frame_id"] if r else None,
                            latency_ms=round(r["latency_ms"],1) if r else None,
                            worker_ms=round(r["worker_ms"],1) if r else None,
                            frame_age_s=round(age,2) if age is not None else None,
                            processing_delay_ms=round((r["completed"]-r["captured"])*1000,1) if r else None,
                            detections=copy.deepcopy(r["detections"]) if r else [])
                if r:
                    for key in ("boat_count","positive_mask_fraction"):
                        if key in r: data[key] = r[key]
                    if images: data["image"] = base64.b64encode(r["jpeg"]).decode("ascii")
                models[name] = data
            data = dict(camera_state=camera_state, camera_error=self.camera_error,
                        capture_frames=self.capture_count, camera_age_s=round(camera_age,2) if camera_age is not None else None,
                        source="Recording" if self.video else "See3CAM USB", models=models, events=list(self.events))
        if images and raw:
            from PIL import Image
            from perception_workers import _jpeg
            data["raw_image"] = base64.b64encode(_jpeg(Image.fromarray(raw[2][:,:,::-1]))).decode("ascii")
            data["raw_frame_id"] = raw[0]
        return data

    def preview_stream(self, name):
        """One latest-frame MJPEG preview per viewer, independent of JSON metrics."""
        from PIL import Image
        from perception_workers import _jpeg
        last_id = -1
        next_due = 0.0
        def current():
            if name == "raw":
                return self.latest
            result = self.models[name]["result"]
            return (result["frame_id"], result["captured"], result["jpeg"]) if result else None
        while not self.stop_event.is_set():
            with self.cv:
                self.cv.wait_for(lambda: self.stop_event.is_set() or (
                    current() is not None and current()[0] != last_id), timeout=1)
                if self.stop_event.is_set():
                    return
                packet = current()
                if packet is None or packet[0] == last_id:
                    continue
            if self.stop_event.wait(max(0, next_due - time.monotonic())):
                return
            # Re-read the newest result after the rate limit; never queue old previews.
            with self.cv:
                packet = current()
                if packet is None or packet[0] == last_id:
                    continue
                last_id, captured, payload = packet
            next_due = time.monotonic() + 1 / 15
            jpeg = _jpeg(Image.fromarray(payload[:, :, ::-1])) if name == "raw" else payload
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nX-Frame-ID: " +
                   str(last_id).encode("ascii") + b"\r\nContent-Length: " +
                   str(len(jpeg)).encode("ascii") + b"\r\n\r\n" + jpeg + b"\r\n")

    def stop(self):
        self.stop_event.set()
        with self.cv: self.cv.notify_all()
        process = getattr(self.source, "process", None)
        if process is not None and process.poll() is None: process.terminate()
        for worker, i, o in self.processes:
            if worker.is_alive(): worker.terminate()
        for worker, i, o in self.processes:
            worker.join(3)
            if worker.is_alive(): worker.kill(); worker.join(2)
        for thread in self.threads: thread.join(2)
        for _, i, o in self.processes:
            i.cancel_join_thread(); o.cancel_join_thread(); i.close(); o.close()


def create_app(engine):
    app = Flask(__name__)
    @app.get("/")
    def dashboard(): return render_template("multi_console.html")
    @app.get("/api/multi_status")
    def status(): return jsonify(engine.status()), {"Cache-Control":"no-store"}
    @app.get("/api/multi_view")
    def view(): return jsonify(engine.status(images=True)), {"Cache-Control":"no-store"}
    @app.get("/preview/<name>")
    def preview(name):
        if name != "raw" and name not in engine.models:
            return "Unknown preview", 404
        return Response(engine.preview_stream(name),
                        mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control":"no-store", "X-Accel-Buffering":"no"})
    @app.get("/snapshot/<name>")
    def snapshot(name):
        with engine.cv:
            r = engine.models.get(name, {}).get("result")
        if r is None: return "No result", 503
        return Response(r["jpeg"], mimetype="image/jpeg", headers={"Content-Disposition":f"attachment; filename={name}-{r['frame_id']}.jpg"})
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--serial")
    source.add_argument("--video",type=Path)
    parser.add_argument("--repo-root",type=Path,default=DEFAULT_ROOT,help=argparse.SUPPRESS)
    parser.add_argument("--device",default="mps")
    parser.add_argument("--port",type=int,default=8081)
    args = parser.parse_args()
    if args.video:
        camera = VideoSource(args.video.resolve())
    else:
        import sys
        sys.path.insert(0,str(args.repo_root/"mcp_auto_sail_test/src"))
        from camera import FFmpegCamera
        camera = FFmpegCamera(args.serial)
    engine = MultiPerception(camera,args.repo_root.resolve(),args.device,bool(args.video))
    def shutdown(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    try:
        engine.start()
        create_app(engine).run(host="127.0.0.1",port=args.port,threaded=True,use_reloader=False)
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
