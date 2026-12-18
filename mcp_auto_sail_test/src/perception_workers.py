"""Independent, persistent inference workers for the live research console."""
import os
import sys
import time
from pathlib import Path
from io import BytesIO


def _jpeg(image):
    from PIL import Image
    stream = BytesIO()
    image.save(stream, format="JPEG", quality=82)
    return stream.getvalue()


def _draw(image, detections):
    from PIL import ImageDraw
    image = image.copy()
    draw = ImageDraw.Draw(image)
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        color = "#41e0e3" if d.get("track_id") is not None else "#67cbff"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        label = f"{d['name']} {d['confidence']:.2f}"
        if d.get("track_id") is not None:
            label = f"#{d['track_id']} " + label
        left, top, right, bottom = draw.textbbox((0, 0), label)
        y = max(0, y1 - (bottom - top) - 5)
        draw.rectangle((x1, y, x1 + right - left + 6, y1 + 1), fill="#102436")
        draw.text((x1 + 3, y), label, fill=color)
    return image


def run_model(name, repo, device, threshold, incoming, outgoing):
    """Spawn target. One model, one process; no cross-model imports."""
    try:
        import numpy as np
        from PIL import Image
        repo = Path(repo)
        if name in ("yolo", "tracking"):
            from ultralytics import YOLO
            weights = (repo / "mcp_auto_sail_test/models/best.pt" if name == "yolo"
                       else repo / "LLM-Maritime-Autonomy/models/maritime_v1_30epoch.pt")
            model = YOLO(str(weights))
            def predict(frame):
                options = dict(conf=threshold, device=device, verbose=False)
                start = time.perf_counter()
                result = (model.track(frame, persist=True, tracker="bytetrack.yaml", **options)
                          if name == "tracking" else model.predict(frame, **options))[0]
                inference = (time.perf_counter() - start) * 1000
                boxes = result.boxes
                detections = []
                if boxes is not None:
                    ids = boxes.id.tolist() if boxes.id is not None else [None] * len(boxes)
                    for xyxy, cls, conf, track in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), ids):
                        detections.append(dict(name=str(result.names[int(cls)]), confidence=float(conf),
                                               bbox=list(map(float, xyxy)), track_id=int(track) if track is not None else None))
                return detections, Image.fromarray(frame[:, :, ::-1]), inference, {}
        elif name == "rfdetr":
            sys.path.insert(0, str(repo / "rf-detr"))
            from detection.detector import MaritimeRFDETR
            model = MaritimeRFDETR(model_size="nano", confidence=threshold, device="cpu", use_colregs_classes=False)
            if model.model is None:
                raise RuntimeError("RF-DETR did not load a real model")
            def predict(frame):
                image = Image.fromarray(frame[:, :, ::-1])
                start = time.perf_counter()
                result = model.detect(image, confidence=threshold)
                inference = (time.perf_counter() - start) * 1000
                detections = [dict(name=d.class_name, confidence=float(d.confidence),
                                   bbox=list(map(float, d.bbox)), track_id=None) for d in result]
                return detections, image, inference, {"boat_count": sum(d["name"] == "boat" for d in detections)}
        elif name == "unet":
            # Calc's inherited checkpoint lookup is relative to its working directory.
            os.chdir(repo / "spatialawareness4sailing")
            sys.path.insert(0, str(repo / "spatialawareness4sailing"))
            from calc.calc import Calc
            import torch
            model = Calc()
            def predict(frame):
                image = Image.fromarray(frame[:, :, ::-1])
                model.set_current_image(_jpeg(image))
                model.preprocess_image()
                start = time.perf_counter()
                with torch.no_grad():
                    mask = model.model(model.current_image).sigmoid().squeeze().cpu().numpy() > .5
                inference = (time.perf_counter() - start) * 1000
                mask_image = Image.fromarray((mask * 255).astype("uint8")).resize(image.size, Image.Resampling.NEAREST)
                m = np.asarray(mask_image) > 0
                arr = np.array(image)
                arr[m] = (arr[m] * .48 + np.array([30, 190, 230]) * .52).astype("uint8")
                return [], Image.fromarray(arr), inference, {"positive_mask_fraction": float(mask.mean())}
        else:
            raise ValueError(f"Unknown model {name}")
        outgoing.put(("ready", None))
        while True:
            packet = incoming.get()
            if packet is None:
                break
            frame_id, captured, frame = packet
            begin = time.monotonic()
            det, image, latency, extra = predict(frame)
            jpeg = _jpeg(image if name == "unet" else _draw(image, det))
            outgoing.put(("result", dict(frame_id=frame_id, captured=captured, detections=det,
                                         latency_ms=latency, worker_ms=(time.monotonic()-begin)*1000,
                                         jpeg=jpeg, **extra)))
    except Exception as exc:
        outgoing.put(("error", f"{type(exc).__name__}: {exc}"))
