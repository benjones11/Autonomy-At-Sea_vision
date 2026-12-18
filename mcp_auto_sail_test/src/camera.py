from abc import ABC, abstractmethod
import subprocess
import numpy as np


class CameraSource(ABC):

    @abstractmethod
    def connect(self):
        pass

    @abstractmethod
    def read_frame(self):
        pass

    @abstractmethod
    def disconnect(self):
        pass


class FFmpegCamera(CameraSource):

    def __init__(self, serial, width=640, height=360):
        self.serial = serial
        self.width = width
        self.height = height
        self.process = None

    def connect(self):
        command = [
            "ffmpeg",
            "-nostdin",
            "-loglevel", "warning",
            "-fflags", "nobuffer",
            "-f", "avfoundation",
            "-video_device_id", f"serial:{self.serial}",
            "-pixel_format", "uyvy422",
            "-framerate", "30",
            "-i", "default:none",
            "-an",
            "-vf", f"scale={self.width}:{self.height}",
            "-pix_fmt", "bgr24",
            "-fps_mode", "passthrough",
            "-f", "rawvideo",
            "pipe:1"
        ]

        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE
        )

    def read_frame(self):
        if self.process is None:
            raise RuntimeError("Camera is not connected")

        frame_size = self.width * self.height * 3
        raw = self.process.stdout.read(frame_size)

        if len(raw) != frame_size:
            return None

        return np.frombuffer(raw, dtype=np.uint8).reshape(
            self.height, self.width, 3
        )

    def disconnect(self):
        if self.process is not None:
            self.process.terminate()

            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

            self.process.stdout.close()
            self.process = None
