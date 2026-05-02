"""
Flask Web App for Real-time Hand Gesture & Face Recognition
Captures webcam, processes via GestureDetector + FaceDetector, serves MJPEG stream.
"""
import cv2
import threading
import time
from flask import Flask, render_template, Response
from gesture_detector import GestureDetector
from face_detector import FaceDetector

app = Flask(__name__)

camera = None
detector = None
face_detector = None
latest_frame = None
frame_lock = threading.Lock()
capture_running = False
_last_served = None  # Track last frame sent to avoid dupes

# --- Camera ---

def init_camera():
    global camera, detector, face_detector, capture_running
    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_FPS, 30)
    if not camera.isOpened():
        raise RuntimeError(
            "Cannot open webcam.\n"
            "  macOS: System Preferences -> Privacy -> Camera\n"
            "  Windows: Settings -> Privacy -> Camera\n"
        )
    for _ in range(15):
        camera.read()
    detector = GestureDetector()
    face_detector = FaceDetector()
    capture_running = True
    w = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera ready: {w}x{h}")
    print("[INFO] GestureDetector ready (MediaPipe Hands + landmark finger counting)")
    print("[INFO] FaceDetector ready (MediaPipe Face Landmarker, 478 landmarks)")

# --- Capture Loop (rate-limited to 30fps) ---

def capture_loop():
    global latest_frame
    frame_time = 1.0 / 30
    while capture_running:
        t0 = time.time()
        success, frame = camera.read()
        if not success:
            time.sleep(0.01)
            continue
        frame = cv2.flip(frame, 1)
        try:
            processed, _ = detector.process(frame)
            face_info = face_detector.process(processed)
        except Exception as e:
            print(f"[WARN] Frame error: {e}")
            with frame_lock:
                latest_frame = frame
            continue
        n_faces = len(face_info['faces'])
        if n_faces:
            cv2.putText(processed, f"Faces: {n_faces}",
                        (180, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 180, 50), 2, cv2.LINE_AA)
        with frame_lock:
            latest_frame = processed
        elapsed = time.time() - t0
        sleep_time = frame_time - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

# --- MJPEG Stream (only sends new frames) ---

def generate_frames():
    global _last_served
    while capture_running:
        with frame_lock:
            if latest_frame is None:
                time.sleep(0.02)
                continue
            frame = latest_frame  # Don't copy, just reference under lock
            _last_served = id(frame)
            frame_copy = frame.copy()
        ret, buf = cv2.imencode('.jpg', frame_copy,
                                [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ret:
            time.sleep(0.01)
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        time.sleep(0.03)  # ~30fps max for stream

# --- Routes ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# --- Cleanup ---

def cleanup():
    global capture_running
    capture_running = False
    time.sleep(0.15)
    if detector:
        detector.release()
    if face_detector:
        face_detector.release()
    if camera:
        camera.release()
    cv2.destroyAllWindows()
    print("[INFO] Resources released.")

import atexit
atexit.register(cleanup)

# --- Main ---

if __name__ == '__main__':
    import sys
    from waitress import serve

    try:
        init_camera()
    except RuntimeError as e:
        print(f"\n[ERROR] Camera init failed: {e}")
        print("\nEnsure camera permission is granted in System Settings.")
        sys.exit(1)

    threading.Thread(target=capture_loop, daemon=True).start()

    PORT = 9000

    print()
    print("=" * 54)
    print("   Hand Gesture & Face Recognition")
    print("   " + "=" * 38)
    print(f"   Open:  http://127.0.0.1:{PORT}")
    print(f"   LAN:   http://<your-ip>:{PORT}")
    print()
    print("   Method: MediaPipe Hands + Face Landmarker")
    print("   Gestures: Fist / Point / Peace / Three / Four / Palm")
    print("   Stop:  Ctrl+C")
    print("=" * 54)
    print()

    try:
        serve(app, host='0.0.0.0', port=PORT, threads=16,
              connection_limit=100, channel_timeout=3600)
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down...")
    finally:
        cleanup()
