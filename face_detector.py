"""
Face Feature Detection Module (Google MediaPipe Face Landmarker)
478 face landmarks with contour rendering and iris-based gaze estimation.
Two long yellow cones converge at the gaze intersection point.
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

GAZE_CONFIG = {
    'left':  {'corner_a': 33,  'corner_b': 133, 'top': 159,
              'bottom': 145, 'iris': 468},
    'right': {'corner_a': 263, 'corner_b': 362, 'top': 386,
              'bottom': 374, 'iris': 473},
}
EAR_THRESHOLD = 0.18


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

    # ---- public API ----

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

            info['faces'].append({
                'idx': idx,
                'center': (nose[0], nose[1]),
                'landmarks': pts,
            })

        self._draw_faces(frame, info['faces'])
        return info

    # ---- gaze helpers ----

    def _eye_state(self, pts, side):
        """Return (origin, dir_normed) or None if eye is closed."""
        cfg = GAZE_CONFIG[side]
        top = pts[cfg['top']]
        bottom = pts[cfg['bottom']]
        ca = pts[cfg['corner_a']]
        cb = pts[cfg['corner_b']]
        iris = pts[cfg['iris']]

        v = np.hypot(top[0] - bottom[0], top[1] - bottom[1])
        h = np.hypot(ca[0] - cb[0], ca[1] - cb[1])
        if h == 0 or v / h < EAR_THRESHOLD:
            return None  # closed

        cx = (ca[0] + cb[0]) // 2
        cy = (ca[1] + cb[1]) // 2
        dx = iris[0] - cx
        dy = iris[1] - cy
        n = np.hypot(dx, dy)
        if n < 1:
            return None

        return ((cx, cy), (dx / n, dy / n))

    @staticmethod
    def _converge(origin_l, dir_l, origin_r, dir_r):
        """Intersect two gaze lines; fall back to parallel projection."""
        x1, y1 = origin_l
        x2, y2 = origin_r
        dx1, dy1 = dir_l
        dx2, dy2 = dir_r

        det = dx1 * dy2 - dy1 * dx2
        eye_sep = np.hypot(x2 - x1, y2 - y1)
        proj_len = eye_sep * 5 + 80

        def _project():
            mx = (x1 + x2) / 2
            my = (y1 + y2) / 2
            avg_dx = (dx1 + dx2) / 2
            avg_dy = (dy1 + dy2) / 2
            return (int(mx + avg_dx * proj_len),
                    int(my + avg_dy * proj_len))

        if abs(det) < 0.01:
            return _project()

        t1 = ((x2 - x1) * dy2 - (y2 - y1) * dx2) / det
        t2 = (dx1 * (y2 - y1) - dy1 * (x2 - x1)) / det

        if t1 < eye_sep * 0.3 or t2 < eye_sep * 0.3:
            return _project()

        ix = x1 + t1 * dx1
        iy = y1 + t1 * dy1
        cur_dist = np.hypot(ix - x1, iy - y1)
        if cur_dist > proj_len * 1.5:
            return (int(x1 + dx1 * proj_len),
                    int(y1 + dy1 * proj_len))

        return (int(ix), int(iy))

    # ---- drawing ----

    def _draw_faces(self, frame, faces):
        for face in faces:
            pts = face['landmarks']
            cx, cy = face['center']

            for contours in self._contours.values():
                for conn in contours:
                    cv2.line(frame, pts[conn.start], pts[conn.end],
                             (255, 180, 50), 1, cv2.LINE_AA)

            # --- gaze cones ---
            left = self._eye_state(pts, 'left')
            right = self._eye_state(pts, 'right')

            if left and right:
                converge = self._converge(
                    left[0], left[1], right[0], right[1])
                self._draw_one_cone(frame, left[0], converge)
                self._draw_one_cone(frame, right[0], converge)
                cv2.circle(frame, converge, 4, (0, 255, 255), -1,
                           cv2.LINE_AA)
            elif left:
                p = (int(left[0][0] + left[1][0] * 100),
                     int(left[0][1] + left[1][1] * 100))
                self._draw_one_cone(frame, left[0], p)
            elif right:
                p = (int(right[0][0] + right[1][0] * 100),
                     int(right[0][1] + right[1][1] * 100))
                self._draw_one_cone(frame, right[0], p)

            cv2.putText(frame, f"Face {face['idx'] + 1}",
                        (cx - 30, max(10, cy - 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 50), 2,
                        cv2.LINE_AA)

    @staticmethod
    def _draw_one_cone(frame, origin, converge, color=(0, 255, 255)):
        ox, oy = origin
        cx, cy = converge
        dx, dy = cx - ox, cy - oy
        dist = np.hypot(dx, dy)
        if dist < 2:
            return

        nx, ny = dx / dist, dy / dist
        px, py = -ny, nx  # perpendicular

        w = 7  # half-width at eye
        p1 = (int(ox + px * w), int(oy + py * w))
        p2 = (int(ox - px * w), int(oy - py * w))

        pts = np.array([p1, p2, (int(cx), int(cy))], np.int32)
        cv2.fillPoly(frame, [pts], color)

    def release(self):
        self._detector.close()
