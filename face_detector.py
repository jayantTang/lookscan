"""
Face Feature Detection Module (Google MediaPipe Face Landmarker)
478 face landmarks with contour rendering and iris-based gaze estimation.
Same precision level as hand detector.
"""
import cv2
import numpy as np
import os
import urllib.request
import ssl

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import RunningMode, face_landmarker

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/"
    "face_landmarker.task"
)
MODEL_CACHE = os.path.join(
    os.path.expanduser("~"), ".cache", "lookscan", "face_landmarker.task"
)

# Eye landmark indices for the 478-landmark model
# Left eye:  corner_outer=33, corner_inner=133, top_center=159, bottom=145
# Right eye: corner_outer=263, corner_inner=362, top_center=386, bottom=374
# Iris centers: left=468, right=473
GAZE_CONFIG = {
    'left':  {'corner_a': 33,  'corner_b': 133, 'top': 159, 'bottom': 145,
              'iris': 468},
    'right': {'corner_a': 263, 'corner_b': 362, 'top': 386, 'bottom': 374,
              'iris': 473},
}
EAR_THRESHOLD = 0.18   # eye closed below this
GAZE_SCALE = 10        # amplify small iris offset for visible cone


def _ensure_model():
    if os.path.exists(MODEL_CACHE):
        return
    os.makedirs(os.path.dirname(MODEL_CACHE), exist_ok=True)
    print(f"[INFO] Downloading MediaPipe face model ...")
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(
            context=ssl._create_unverified_context()))
    with opener.open(MODEL_URL) as resp, open(MODEL_CACHE, 'wb') as f:
        f.write(resp.read())
    print(f"[INFO] Face model cached at {MODEL_CACHE}")


class FaceDetector:
    """Real-time face landmark detector with iris-based gaze estimation."""

    def __init__(self):
        _ensure_model()

        base_opts = python.BaseOptions(model_asset_path=MODEL_CACHE)
        opts = vision.FaceLandmarkerOptions(
            base_options=base_opts,
            num_faces=4,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            running_mode=RunningMode.IMAGE,
        )
        self._detector = vision.FaceLandmarker.create_from_options(opts)

        flc = face_landmarker.FaceLandmarksConnections
        self._contours = {
            'oval': flc.FACE_LANDMARKS_FACE_OVAL,
            'left_eye': flc.FACE_LANDMARKS_LEFT_EYE,
            'right_eye': flc.FACE_LANDMARKS_RIGHT_EYE,
            'left_eyebrow': flc.FACE_LANDMARKS_LEFT_EYEBROW,
            'right_eyebrow': flc.FACE_LANDMARKS_RIGHT_EYEBROW,
            'lips': flc.FACE_LANDMARKS_LIPS,
        }

    def process(self, frame):
        h, w = frame.shape[:2]
        info = {'faces': []}

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        mp_result = self._detector.detect(mp_image)

        if not mp_result.face_landmarks:
            return info

        for idx, landmarks in enumerate(mp_result.face_landmarks):
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
            nose = pts[4] if len(pts) > 4 else pts[0]

            gaze_left = self._gaze_vector(pts, 'left')
            gaze_right = self._gaze_vector(pts, 'right')

            info['faces'].append({
                'idx': idx,
                'center': (nose[0], nose[1]),
                'landmarks': pts,
                'gaze_left': gaze_left,
                'gaze_right': gaze_right,
            })

        self._draw_faces(frame, info['faces'])
        return info

    def _gaze_vector(self, pts, side):
        """Return (origin, tip) for gaze cone, or None if eye closed."""
        cfg = GAZE_CONFIG[side]
        top = pts[cfg['top']]
        bottom = pts[cfg['bottom']]
        corner_a = pts[cfg['corner_a']]
        corner_b = pts[cfg['corner_b']]
        iris = pts[cfg['iris']]

        # Eye Aspect Ratio
        v = np.hypot(top[0] - bottom[0], top[1] - bottom[1])
        h = np.hypot(corner_a[0] - corner_b[0], corner_a[1] - corner_b[1])
        if h == 0:
            return None
        if v / h < EAR_THRESHOLD:
            return None  # eye closed

        # Eye center = midpoint of corners
        cx = (corner_a[0] + corner_b[0]) // 2
        cy = (corner_a[1] + corner_b[1]) // 2

        # Gaze offset from eye center to iris
        dx = iris[0] - cx
        dy = iris[1] - cy

        # Amplify for visibility
        tip_x = int(cx + dx * GAZE_SCALE)
        tip_y = int(cy + dy * GAZE_SCALE)

        return ((cx, cy), (tip_x, tip_y))

    def _draw_faces(self, frame, faces):
        for face in faces:
            pts = face['landmarks']
            cx, cy = face['center']

            for contours in self._contours.values():
                for conn in contours:
                    cv2.line(frame, pts[conn.start], pts[conn.end],
                             (255, 180, 50), 1, cv2.LINE_AA)

            for g in (face['gaze_left'], face['gaze_right']):
                if g is not None:
                    self._draw_gaze_cone(frame, g[0], g[1])

            cv2.putText(frame, f"Face {face['idx'] + 1}",
                        (cx - 30, max(10, cy - 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 50), 2,
                        cv2.LINE_AA)

    def _draw_gaze_cone(self, frame, origin, tip, color=(0, 255, 255)):
        """Draw a filled arrow cone from origin toward tip."""
        ox, oy = origin
        tx, ty = tip
        dx, dy = tx - ox, ty - oy
        dist = np.hypot(dx, dy)
        if dist < 2:
            return

        nx, ny = dx / dist, dy / dist
        px, py = -ny, nx  # perpendicular

        # Cone base at 40% of total length
        b_cx = int(ox + nx * dist * 0.4)
        b_cy = int(oy + ny * dist * 0.4)
        bw = 5

        cone = np.array([
            [ox, oy],
            [tx, ty],
            [b_cx + int(px * bw), b_cy + int(py * bw)],
            [b_cx - int(px * bw), b_cy - int(py * bw)],
        ], np.int32)
        cv2.fillPoly(frame, [cone], color)

    def release(self):
        self._detector.close()
