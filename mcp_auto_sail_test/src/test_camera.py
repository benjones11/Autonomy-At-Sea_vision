import cv2
from camera import FFmpegCamera

camera = FFmpegCamera(serial="172C810828020900")

try:
    camera.connect()

    while True:
        frame = camera.read_frame()
        print("Frame received", flush=True)

        if frame is None:
            print("Frame acquisition failed")
            break

        cv2.imshow("Autonomy at Sea", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.disconnect()
    cv2.destroyAllWindows()
