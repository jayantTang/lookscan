"""
Face Feature Detection Module (Google MediaPipe Face Landmarker)
478 face landmarks with contour-based rendering.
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
    """Real-time face landmark detector using MediaPipe Face Landmarker."""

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
        """Detect faces, draw landmarks on frame, return info."""
        h, w = frame.shape[:2]
        info = {'faces': []}

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        mp_result = self._detector.detect(mp_image)

        if not mp_result.face_landmarks:
            return info

        for idx, landmarks in enumerate(mp_result.face_landmarks):
            points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
            nose = points[4] if len(points) > 4 else points[0]
            info['faces'].append({
                'idx': idx,
                'center': (nose[0], nose[1]),
                'landmarks': points,
            })

        self._draw_faces(frame, info['faces'])
        return info

    def _draw_faces(self, frame, faces):
        for face in faces:
            points = face['landmarks']
            cx, cy = face['center']

            for contours in self._contours.values():
                for conn in contours:
                    cv2.line(frame, points[conn.start], points[conn.end],
                             (255, 180, 50), 1, cv2.LINE_AA)

            cv2.putText(frame, f"Face {face['idx'] + 1}",
                        (cx - 30, max(10, cy - 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 50), 2,
                        cv2.LINE_AA)

    def release(self):
        self._detector.close()
