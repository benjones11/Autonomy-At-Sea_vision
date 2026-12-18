import cv2
import time
from pathlib import Path
from ultralytics import YOLO
from camera import FFmpegCamera

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best.pt"


def main():
    model = YOLO(str(MODEL_PATH))

    camera = FFmpegCamera(
        serial="172C810828020900"
    )

    try:
        camera.connect()

        while True:
            frame = camera.read_frame()

            if frame is None:
                print("Frame acquisition failed")
                break

            start = time.perf_counter()

            results = model.predict(
                source=frame,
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

            cv2.imshow("Autonomy at Sea - Live Detection", annotated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
