"""
Face Feature Detection Module (Google MediaPipe Face Landmarker)
478 face landmarks with contour rendering and iris-based gaze estimation.
Two long yellow cones converge at the gaze focus point.
"""
import cv2
import numpy as np
from collections import deque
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
SMOOTH_WINDOW = 5   # frames of convergence history per face
SMOOTH_ALPHA = 0.25  # per-frame EMA weight for gaze direction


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
    """Real-time face landmark detector with smoothed iris-based gaze."""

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

        # per-face smoothed gaze direction & convergence
        self._smooth_dir_l = {}   # key: face_idx, val: (dx, dy)
        self._smooth_dir_r = {}
        self._conv_history = {}   # key: face_idx, val: deque of (x, y)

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

    # ---- eye state ----

    def _eye_state(self, pts, side):
        """Return (origin, dir_normed) or None if eye closed."""
        cfg = GAZE_CONFIG[side]
        top = pts[cfg['top']]
        bottom = pts[cfg['bottom']]
        ca = pts[cfg['corner_a']]
        cb = pts[cfg['corner_b']]
        iris = pts[cfg['iris']]

        v = np.hypot(top[0] - bottom[0], top[1] - bottom[1])
        h = np.hypot(ca[0] - cb[0], ca[1] - cb[1])
        if h == 0 or v / h < EAR_THRESHOLD:
            return None

        cx = (ca[0] + cb[0]) // 2
        cy = (ca[1] + cb[1]) // 2

        dx = iris[0] - cx
        dy = iris[1] - cy
        n = np.hypot(dx, dy)
        if n < 1:
            return None

        return ((cx, cy), (dx / n, dy / n))

    # ---- smoothed gaze projection ----

    def _smoothed_gaze(self, face_idx, origin_l, dir_l, origin_r, dir_r):
        """Return stable convergence point for this face."""
        # EMA-smoothed eye directions
        for eye_side, raw_dir, key in [
            ('l', dir_l, self._smooth_dir_l),
            ('r', dir_r, self._smooth_dir_r),
        ]:
            if raw_dir is None:
                continue
            prev = key.get(face_idx)
            if prev is None:
                key[face_idx] = raw_dir
            else:
                sx = prev[0] * (1 - SMOOTH_ALPHA) + raw_dir[0] * SMOOTH_ALPHA
                sy = prev[1] * (1 - SMOOTH_ALPHA) + raw_dir[1] * SMOOTH_ALPHA
                sn = np.hypot(sx, sy)
                if sn > 0:
                    key[face_idx] = (sx / sn, sy / sn)
                else:
                    key[face_idx] = raw_dir

        sdl = self._smooth_dir_l.get(face_idx, dir_l)
        sdr = self._smooth_dir_r.get(face_idx, dir_r)

        # convergence = midpoint + average_smoothed_dir * projection_distance
        mid_x = (origin_l[0] + origin_r[0]) // 2
        mid_y = (origin_l[1] + origin_r[1]) // 2

        avg_dx = sdl[0] + sdr[0]
        avg_dy = sdl[1] + sdr[1]
        avg_n = np.hypot(avg_dx, avg_dy)
        if avg_n > 0:
            avg_dx /= avg_n
            avg_dy /= avg_n

        eye_sep = np.hypot(origin_r[0] - origin_l[0],
                           origin_r[1] - origin_l[1])
        proj_len = eye_sep * 6 + 120

        converge = (int(mid_x + avg_dx * proj_len),
                    int(mid_y + avg_dy * proj_len))

        # windowed smoothing of convergence point
        if face_idx not in self._conv_history:
            self._conv_history[face_idx] = deque(maxlen=SMOOTH_WINDOW)
        history = self._conv_history[face_idx]
        history.append(converge)

        total_x = sum(p[0] for p in history)
        total_y = sum(p[1] for p in history)
        n_pts = len(history)
        return (total_x // n_pts, total_y // n_pts)

    # ---- drawing ----

    def _draw_faces(self, frame, faces):
        for face in faces:
            pts = face['landmarks']
            cx, cy = face['center']
            fidx = face['idx']

            for contours in self._contours.values():
                for conn in contours:
                    cv2.line(frame, pts[conn.start], pts[conn.end],
                             (255, 180, 50), 1, cv2.LINE_AA)

            # --- gaze cones ---
            left = self._eye_state(pts, 'left')
            right = self._eye_state(pts, 'right')

            if left and right:
                origin_l, dir_l = left
                origin_r, dir_r = right
                converge = self._smoothed_gaze(
                    fidx, origin_l, dir_l, origin_r, dir_r)
                self._draw_one_cone(frame, origin_l, converge)
                self._draw_one_cone(frame, origin_r, converge)
                cv2.circle(frame, converge, 4, (0, 255, 255), -1,
                           cv2.LINE_AA)
            elif left:
                origin_l, dir_l = left
                p = (int(origin_l[0] + dir_l[0] * 100),
                     int(origin_l[1] + dir_l[1] * 100))
                self._draw_one_cone(frame, origin_l, p)
            elif right:
                origin_r, dir_r = right
                p = (int(origin_r[0] + dir_r[0] * 100),
                     int(origin_r[1] + dir_r[1] * 100))
                self._draw_one_cone(frame, origin_r, p)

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
        px, py = -ny, nx

        w = 7
        p1 = (int(ox + px * w), int(oy + py * w))
        p2 = (int(ox - px * w), int(oy - py * w))

        pts = np.array([p1, p2, (int(cx), int(cy))], np.int32)
        cv2.fillPoly(frame, [pts], color)

    def release(self):
        self._detector.close()
