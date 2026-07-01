"""
FastAPI server — receives launch command from the React frontend,
runs the OpenCV + MediaPipe pipeline in a separate thread,
and streams the processed video frames to the frontend.
"""

# Monkey-patch ctypes to fix mediapipe loading issue on Python 3.14 (free function not found in dynamic library)
import ctypes
import os

try:
    libc = ctypes.CDLL('msvcrt') if os.name == 'nt' else None
    free_func = libc.free if libc is not None else None
    orig_getattr = ctypes.CDLL.__getattr__
    def custom_getattr(self, name):
        if name == 'free' and free_func is not None:
            return free_func
        return orig_getattr(self, name)
    ctypes.CDLL.__getattr__ = custom_getattr
except Exception as e:
    print(f"[NeuralKinetics] Ctypes monkey-patch warning: {e}")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import threading
import asyncio
import uvicorn

# Import backend modules
from vision.camera import CameraCapture
from vision.hand_tracker import HandTracker
from vision.gesture_engine import GestureEngine
from math_engine.coordinates import CoordinateMapper
from math_engine.polygon import PolygonBuilder
from math_engine.shape_classifier import ShapeClassifier
from renderer.mesh_builder import MeshBuilder
from renderer.scene import SceneRenderer

app = FastAPI(title="NeuralKinetics API")

# Allow React dev server to call us
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instantiate pipelines globally
camera = CameraCapture(width=640, height=480)
tracker = HandTracker(max_hands=2)
gesture = GestureEngine()
coords = CoordinateMapper()
polygon = PolygonBuilder()
classifier = ShapeClassifier()
mesh_builder = MeshBuilder()
scene = SceneRenderer()


def _run_camera_thread():
    """Run the blocking camera loop in a separate thread."""
    camera.run(
        tracker=tracker,
        gesture_engine=gesture,
        coord_mapper=coords,
        polygon_builder=polygon,
        shape_classifier=classifier,
        mesh_builder=mesh_builder,
        scene_renderer=scene,
    )


@app.post("/launch")
def launch_pipeline():
    """Launch the background camera capture thread."""
    if not camera.is_running:
        camera.is_running = True
        polygon.reset()
        scene.clear()
        
        thread = threading.Thread(target=_run_camera_thread, daemon=True)
        thread.start()
        print("[NeuralKinetics] Camera thread launched.")
    return {"status": "launched"}


async def frame_generator():
    """Fast async generator to yield the latest frame bytes at ~33 FPS."""
    while camera.is_running:
        if camera.latest_frame_bytes is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + camera.latest_frame_bytes + b'\r\n')
        await asyncio.sleep(0.03)


@app.get("/video_feed")
def video_feed():
    """Return the real-time processed camera feed as an MJPEG stream."""
    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/close")
def close_pipeline():
    """Stop the camera capture and release the webcam resource."""
    camera.is_running = False
    return {"status": "closed"}


@app.get("/status")
def get_status():
    """Check if the camera pipeline is running."""
    return {"running": camera.is_running}


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
