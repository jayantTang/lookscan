"""
Hand Gesture Detection Module (Google MediaPipe Hands — Tasks API)
Industry standard: palm detection + hand landmark model.
Robust to lighting, skin tone, background. No manual thresholds.
"""
import cv2
import numpy as np
from collections import deque
import time
import os
import urllib.request
import ssl

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import RunningMode

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/"
    "hand_landmarker.task"
)
MODEL_CACHE = os.path.join(
    os.path.expanduser("~"), ".cache", "lookscan", "hand_landmarker.task"
)


def _ensure_model():
    if os.path.exists(MODEL_CACHE):
        return
    os.makedirs(os.path.dirname(MODEL_CACHE), exist_ok=True)
    print(f"[INFO] Downloading MediaPipe hand model ...")
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(
            context=ssl._create_unverified_context()))
    with opener.open(MODEL_URL) as resp, open(MODEL_CACHE, 'wb') as f:
        f.write(resp.read())
    print(f"[INFO] Model cached at {MODEL_CACHE}")


class GestureDetector:
    """Real-time hand gesture detector using MediaPipe Hands landmarks."""

    GESTURES = {
        0: "Fist",
        1: "Point",
        2: "Peace",
        3: "Three",
        4: "Four",
        5: "Open Palm",
    }

    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (5, 6), (6, 7), (7, 8),
        (9, 10), (10, 11), (11, 12),
        (13, 14), (14, 15), (15, 16),
        (17, 18), (18, 19), (19, 20),
        (0, 5), (0, 17), (5, 9), (9, 13), (13, 17),
    ]

    FINGER_TIP_IDS = [4, 8, 12, 16, 20]
    # (mcp, pip, dip, tip, is_thumb) — multi-criteria finger extension check
    FINGER_CONFIGS = [
        (2,  3,  3,  4,  True),   # thumb:  MCP→IP→tip (no DIP)
        (5,  6,  7,  8,  False),  # index:  MCP→PIP→DIP→tip
        (9,  10, 11, 12, False),  # middle: MCP→PIP→DIP→tip
        (13, 14, 15, 16, False),  # ring:   MCP→PIP→DIP→tip
        (17, 18, 19, 20, False),  # pinky:  MCP→PIP→DIP→tip
    ]
    ANGLE_THRESHOLD = 150  # degrees — must exceed this at PIP/IP
    DISTANCE_RATIO = 1.03  # tip must be >3% farther from wrist than PIP

    def __init__(self):
        self.fps_history = deque(maxlen=30)
        self._prev_time = time.time()
        self._gesture_history = deque(maxlen=5)

        _ensure_model()

        base_opts = python.BaseOptions(model_asset_path=MODEL_CACHE)
        opts = vision.HandLandmarkerOptions(
            base_options=base_opts,
            num_hands=6,
            min_hand_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=RunningMode.IMAGE,
        )
        self._detector = vision.HandLandmarker.create_from_options(opts)

    def process(self, frame):
        current_time = time.time()
        elapsed = current_time - self._prev_time
        self._prev_time = current_time
        if elapsed > 0:
            self.fps_history.append(1.0 / elapsed)
        fps = sum(self.fps_history) / max(1, len(self.fps_history))

        result_frame = frame.copy()
        info = self._detect_hand(result_frame)
        info['fps'] = fps
        self._draw_overlay(result_frame, info)
        return result_frame, info

    def _detect_hand(self, frame):
        h, w = frame.shape[:2]
        result = {'hands': []}

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp = int(time.time() * 1000)
        mp_result = self._detector.detect(mp_image)

        if not mp_result.hand_landmarks:
            return result

        for idx, hand_landmarks in enumerate(mp_result.hand_landmarks):
            points = []
            for lm in hand_landmarks:
                points.append((int(lm.x * w), int(lm.y * h)))

            fx = (points[5][0] + points[17][0]) // 2
            fy = points[0][1]
            palm = (fx, fy)

            finger_count = self._count_fingers(points)

            gesture = self.GESTURES.get(
                finger_count, f"{finger_count} Fingers")

            finger_tips = [points[i] for i in self.FINGER_TIP_IDS]

            result['hands'].append({
                'label': 'Hand',
                'gesture': gesture,
                'finger_count': finger_count,
                'palm': palm,
                'landmarks': points,
                'finger_tips': finger_tips,
            })

        if result['hands']:
            primary = result['hands'][0]
            self._gesture_history.append(primary['gesture'])
            primary['gesture'] = max(
                set(self._gesture_history),
                key=self._gesture_history.count)

        self._draw_all_hands(frame, result['hands'])
        return result

    def _count_fingers(self, points):
        wrist = points[0]
        count = 0
        for mcp, pip, dip, tip, is_thumb in self.FINGER_CONFIGS:
            pip_angle = self._joint_angle(
                points[mcp], points[pip], points[tip])
            if pip_angle < self.ANGLE_THRESHOLD:
                continue

            if not is_thumb:
                dip_angle = self._joint_angle(
                    points[pip], points[dip], points[tip])
                if dip_angle < self.ANGLE_THRESHOLD:
                    continue

            d_tip = np.hypot(
                points[tip][0] - wrist[0], points[tip][1] - wrist[1])
            d_pip = np.hypot(
                points[pip][0] - wrist[0], points[pip][1] - wrist[1])
            if d_pip > 0 and d_tip / d_pip < self.DISTANCE_RATIO:
                continue

            count += 1
        return count

    @staticmethod
    def _joint_angle(a, b, c):
        """Angle at point b (between vectors ba and bc) in degrees."""
        ba = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float64)
        bc = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float64)
        na, nc = np.linalg.norm(ba), np.linalg.norm(bc)
        if na == 0 or nc == 0:
            return 180
        cos_val = np.dot(ba, bc) / (na * nc)
        cos_val = np.clip(cos_val, -1.0, 1.0)
        return np.degrees(np.arccos(cos_val))

    def _draw_all_hands(self, frame, hands):
        for hd in hands:
            self._draw_hand(frame, hd)

    def _draw_hand(self, frame, hd):
        for pt in hd['landmarks']:
            cv2.circle(frame, pt, 2, (0, 200, 0), -1)

        for i, j in self.HAND_CONNECTIONS:
            cv2.line(frame, hd['landmarks'][i], hd['landmarks'][j],
                     (0, 220, 0), 2, cv2.LINE_AA)

        for ft in hd['finger_tips']:
            cv2.circle(frame, ft, 6, (0, 255, 100), -1, cv2.LINE_AA)

        cx, cy = hd['palm']
        cv2.circle(frame, (cx, cy), 7, (0, 220, 220), -1, cv2.LINE_AA)

        label_x = max(10, cx - 55)
        label_y = max(30, cy - 60)
        cv2.putText(frame, hd['gesture'],
                    (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(frame, f"{hd['finger_count']} finger(s)",
                    (label_x, label_y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
                    cv2.LINE_AA)

    def _draw_overlay(self, frame, info):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 72), (18, 18, 32), -1)
        cv2.addWeighted(overlay, 0.58, frame, 0.42, 0, frame)
        cv2.putText(frame, f"FPS: {info['fps']:.1f}",
                    (14, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 100), 2, cv2.LINE_AA)
        n_hands = len(info['hands'])
        cv2.putText(frame, f"Hands: {n_hands}",
                    (14, 58), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (170, 170, 180), 1, cv2.LINE_AA)
        if n_hands == 0:
            cv2.putText(frame, "Waiting for hand ...",
                        (w // 2 - 105, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (120, 120, 140), 2, cv2.LINE_AA)
        if info['hands']:
            hd = info['hands'][0]
            summary = (f"Gesture: {hd['gesture']}   |   "
                       f"Fingers: {hd['finger_count']}")
            overlay2 = frame.copy()
            cv2.rectangle(overlay2, (0, h - 36), (w, h), (18, 18, 32), -1)
            cv2.addWeighted(overlay2, 0.58, frame, 0.42, 0, frame)
            (tw, _), _ = cv2.getTextSize(summary,
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.putText(frame, summary,
                        (w // 2 - tw // 2, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 50), 2, cv2.LINE_AA)
        lx = w - 250
        ly = h - 18
        items = [
            ((0, 255, 0), "Hand"),
            ((0, 255, 100), "Tips"),
            ((0, 220, 220), "Center"),
            ((255, 180, 50), "Face"),
            ((0, 255, 255), "Gaze"),
        ]
        for i, (color, label) in enumerate(items):
            off = i * 70
            cv2.circle(frame, (lx + off, ly), 5, color, -1, cv2.LINE_AA)
            cv2.putText(frame, label, (lx + off + 8, ly + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (190, 190, 200), 1,
                        cv2.LINE_AA)

    def release(self):
        self._detector.close()
