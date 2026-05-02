"""
Hand Gesture Detection Module (Pure OpenCV)
Skin color detection + contour shape filtering + circle intersection method.
Industry-standard, no models, robust to false positives.
"""

import cv2
import numpy as np
from collections import deque
import time


class GestureDetector:
    """Real-time hand gesture detector with shape-based false-positive filtering."""

    GESTURES = {
        0: "Fist",
        1: "Point",
        2: "Peace",
        3: "Three",
        4: "Four",
        5: "Open Palm",
    }

    def __init__(self):
        self.fps_history = deque(maxlen=30)
        self._prev_time = time.time()
        self._gesture_history = deque(maxlen=5)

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

    def _skin_mask(self, frame):
        """Create binary skin mask with tight thresholds to reduce false positives."""
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        lower_ycb = np.array([0, 135, 85], dtype=np.uint8)
        upper_ycb = np.array([255, 170, 125], dtype=np.uint8)
        mask = cv2.inRange(ycrcb, lower_ycb, upper_ycb)

        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        mask = cv2.GaussianBlur(mask, (3, 3), 0)
        _, mask = cv2.threshold(mask, 30, 255, cv2.THRESH_BINARY)
        return mask

    def _is_hand_like(self, contour, area):
        """Shape-based filtering to reject non-hand contours."""
        if area < 5000:
            return False

        # Bounding rectangle aspect ratio
        x, y, bw, bh = cv2.boundingRect(contour)
        aspect = bw / max(bh, 1)
        if aspect < 0.3 or aspect > 3.0:
            return False

        # Solidity: area / convex hull area
        try:
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area < 1:
                return False
            solidity = area / hull_area
            if solidity < 0.35 or solidity > 0.92:
                return False
        except cv2.error:
            return False

        # Extent: area / bounding rect area
        rect_area = bw * bh
        if rect_area < 1:
            return False
        extent = area / rect_area
        if extent < 0.2 or extent > 0.85:
            return False

        # Contour perimeter check (hand has significant perimeter vs area)
        try:
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / max(perimeter * perimeter, 1)
            if circularity > 0.85:
                return False  # Too circular (likely not a hand)
        except cv2.error:
            pass

        return True

    def _detect_hand(self, frame):
        h, w = frame.shape[:2]
        result = {'hands': []}

        skin = self._skin_mask(frame)
        contours, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return result

        hand_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(hand_contour)

        if not self._is_hand_like(hand_contour, area):
            return result

        # Convex hull
        try:
            hull = cv2.convexHull(hand_contour)
            hull_approx = cv2.approxPolyDP(hull, 3, True)
        except cv2.error:
            hull_approx = np.array([hand_contour[0]])

        # Palm center
        try:
            M = cv2.moments(hand_contour)
            if M['m00'] == 0:
                return result
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
        except (cv2.error, ZeroDivisionError):
            return result

        # Convexity defects
        defect_pts = []
        valid_defect_count = 0
        try:
            hull_idx = cv2.convexHull(hand_contour, returnPoints=False)
            if hull_idx is not None and len(hull_idx) >= 3:
                hull_idx = np.sort(hull_idx, axis=0)
                defects = cv2.convexityDefects(hand_contour, hull_idx)
                if defects is not None:
                    for i in range(defects.shape[0]):
                        s, e, f, d_val = defects[i, 0]
                        sp = tuple(hand_contour[s][0])
                        ep = tuple(hand_contour[e][0])
                        fp = tuple(hand_contour[f][0])
                        a = np.hypot(sp[0] - fp[0], sp[1] - fp[1])
                        b = np.hypot(ep[0] - fp[0], ep[1] - fp[1])
                        c = np.hypot(sp[0] - ep[0], sp[1] - ep[1])
                        if c > 0 and a > 0 and b > 0:
                            cos_a = np.clip((a * a + b * b - c * c) / (2 * a * b),
                                            -1.0, 1.0)
                            angle = np.degrees(np.arccos(cos_a))
                            if angle < 85 and d_val / 256 > 30:
                                valid_defect_count += 1
                                defect_pts.append(fp)
        except cv2.error:
            pass

        # Circle intersection finger count
        finger_count = self._circle_intersection_count(hand_contour, cx, cy)
        if finger_count == 0 and valid_defect_count > 0:
            finger_count = valid_defect_count + 1
        finger_count = max(0, min(5, finger_count))

        # Finger tips from hull
        finger_tips = []
        try:
            min_y = cy - int(np.sqrt(area) * 0.3)
            for hp in hull_approx:
                px, py = hp[0]
                if py < min_y:
                    d = np.hypot(px - cx, py - cy)
                    if d > np.sqrt(area) * 0.45:
                        finger_tips.append((px, py))
        except (cv2.error, IndexError):
            pass

        gesture = self.GESTURES.get(finger_count, f"{finger_count} Fingers")
        self._gesture_history.append(gesture)
        smoothed = max(set(self._gesture_history),
                       key=self._gesture_history.count)

        result['hands'].append({
            'label': 'Hand',
            'gesture': smoothed,
            'finger_count': finger_count,
            'palm': (cx, cy),
        })

        # --- Drawing ---
        cv2.drawContours(frame, [hand_contour], -1, (0, 200, 0), 2,
                         cv2.LINE_AA)
        cv2.drawContours(frame, [hull_approx], -1, (255, 80, 0), 2,
                         cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 9, (0, 220, 220), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 11, (255, 255, 255), 2, cv2.LINE_AA)

        max_dist = 0
        for pt in hand_contour:
            d = np.hypot(pt[0][0] - cx, pt[0][1] - cy)
            max_dist = max(max_dist, d)
        ref_radius = int(max_dist * 0.65)
        cv2.circle(frame, (cx, cy), ref_radius, (200, 200, 200), 1,
                   cv2.LINE_AA)

        for dp in defect_pts:
            cv2.circle(frame, dp, 7, (0, 140, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, dp, 8, (255, 255, 255), 1, cv2.LINE_AA)
        for ft in finger_tips:
            cv2.circle(frame, ft, 8, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.circle(frame, ft, 10, (255, 255, 255), 2, cv2.LINE_AA)

        label_x = max(10, cx - 55)
        label_y = max(30, cy - 55)
        cv2.putText(frame, smoothed,
                    (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(frame, f"{finger_count} finger(s)",
                    (label_x, label_y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
                    cv2.LINE_AA)

        return result

    def _circle_intersection_count(self, contour, cx, cy):
        try:
            max_dist = 0
            for pt in contour:
                d = np.hypot(pt[0][0] - cx, pt[0][1] - cy)
                max_dist = max(max_dist, d)
            if max_dist < 20:
                return 0
            radius = int(max_dist * 0.65)
            transitions = 0
            prev_state = None
            for i in range(len(contour)):
                pt = contour[i][0]
                d = np.hypot(pt[0] - cx, pt[1] - cy)
                state = 1 if d >= radius else 0
                if prev_state is not None and prev_state != state:
                    transitions += 1
                prev_state = state
            first_pt = contour[0][0]
            first_d = np.hypot(first_pt[0] - cx, first_pt[1] - cy)
            first_state = 1 if first_d >= radius else 0
            if prev_state is not None and prev_state != first_state:
                transitions += 1
            return transitions // 2
        except (cv2.error, IndexError):
            return 0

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
        lx = w - 220
        ly = h - 18
        items = [
            ((0, 255, 0), "Tips"),
            ((0, 140, 255), "Valleys"),
            ((255, 80, 0), "Hull"),
            ((200, 200, 200), "Ref"),
        ]
        for i, (color, label) in enumerate(items):
            off = i * 58
            cv2.circle(frame, (lx + off, ly), 5, color, -1, cv2.LINE_AA)
            cv2.putText(frame, label, (lx + off + 8, ly + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (190, 190, 200), 1,
                        cv2.LINE_AA)

    def release(self):
        pass
