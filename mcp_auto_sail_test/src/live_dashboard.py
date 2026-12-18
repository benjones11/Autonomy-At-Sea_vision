import cv2
import time
from flask import Flask, Response
from ultralytics import YOLO
from camera import FFmpegCamera
from live_detection import MODEL_PATH

app = Flask(__name__)
model = YOLO(str(MODEL_PATH))


def generate_frames():
    camera = FFmpegCamera(
        serial="172C810828020900"
    )

    try:
        camera.connect()

        while True:
            frame = camera.read_frame()

            if frame is None:
                break

            start = time.perf_counter()

            results = model.predict(
                frame,
                conf=0.5,
                device="mps",
                verbose=False
            )

            latency = (time.perf_counter() - start) * 1000
            annotated = results[0].plot()

            cv2.putText(
                annotated,
                f"Inference: {latency:.1f} ms",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            success, buffer = cv2.imencode(
                ".jpg", annotated
            )

            if success:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + buffer.tobytes()
                    + b"\r\n"
                )

    finally:
        camera.disconnect()


@app.route("/")
def dashboard():
    return """
    <html>
    <head>
        <title>Autonomy at Sea</title>
        <style>
            body {
                background: #09131d;
                color: white;
                font-family: Arial, sans-serif;
                padding: 30px;
            }
            img {
                width: 100%;
                max-width: 1000px;
                border: 1px solid #345;
                border-radius: 8px;
            }
            p { color: #42d6bd; }
        </style>
    </head>
    <body>
        <h1>Autonomy at Sea</h1>
        <p>Local Maritime Perception Console</p>
        <h2>Live YOLO Detection</h2>
        <img src="/video_feed">
    </body>
    </html>
    """


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
