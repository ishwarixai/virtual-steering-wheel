import cv2
import mediapipe as mp
import numpy as np
import math
import time
import platform
from pynput.keyboard import Key, Controller

CAMERA_INDEX       = 0
DEAD_ZONE_DEG      = 12
RELEASE_ZONE_DEG   = 6
SOFT_ZONE_DEG      = 25
FLIP_CAMERA        = True
SHOW_ANGLE         = True
MIN_DETECTION_CONF = 0.7
MIN_TRACKING_CONF  = 0.5
GRACE_FRAMES       = 8

# --- Pinch gesture tuning (Accelerator / Brake) ---
PINCH_CLOSE_RATIO  = 0.35   # pinch distance / palm size below this => considered "closed"
PINCH_OPEN_RATIO   = 0.55   # above this => considered "open" (hysteresis gap avoids flicker)
PINCH_DEBOUNCE     = 2      # consecutive frames required before toggling state
PINCH_GRACE_FRAMES = 6      # frames a hand can be missing before we force-release the key

CLR_WHEEL   = (80, 200, 255)
CLR_LEFT    = (60, 120, 255)
CLR_RIGHT   = (50, 220, 140)
CLR_NEUTRAL = (200, 200, 200)
CLR_TEXT    = (255, 255, 255)
CLR_ACCENT  = (0, 180, 255)
CLR_HAND_L  = (255, 130, 60)
CLR_HAND_R  = (60, 230, 130)
CLR_THROTTLE = (60, 230, 130)
CLR_BRAKE    = (60, 80, 240)

keyboard   = Controller()
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def _dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


class SteeringController:
    def __init__(self):
        self.keys_held     = {Key.left: False, Key.right: False, Key.up: False, Key.down: False}
        self.angle_history = []
        self.HISTORY_LEN   = 1

    def _press(self, key):
        if not self.keys_held[key]:
            keyboard.press(key)
            self.keys_held[key] = True

    def _release(self, key):
        if self.keys_held[key]:
            keyboard.release(key)
            self.keys_held[key] = False

    # Public wrappers so other components (e.g. pinch gestures) can drive
    # the same key-state bookkeeping without touching "private" internals.
    def press_key(self, key):
        self._press(key)

    def release_key(self, key):
        self._release(key)

    def release_all(self):
        for key in list(self.keys_held.keys()):
            try:
                keyboard.release(key)
            except Exception:
                pass
            self.keys_held[key] = False
        self.angle_history.clear()

    def release_steering(self):
        """Release only the left/right steering keys (used when the two
        steering hands are lost) without disturbing accelerator/brake state."""
        self._release(Key.left)
        self._release(Key.right)
        self.angle_history.clear()

    def smooth_angle(self, raw_angle: float) -> float:
        self.angle_history.append(raw_angle)
        if len(self.angle_history) > self.HISTORY_LEN:
            self.angle_history.pop(0)
        return float(np.mean(self.angle_history))

    def update(self, left_wrist, right_wrist):
        dx = right_wrist[0] - left_wrist[0]
        dy = right_wrist[1] - left_wrist[1]

        raw_angle_rad = math.atan2(dy, dx)
        raw_angle_deg = math.degrees(raw_angle_rad)
        angle = self.smooth_angle(raw_angle_deg)

        direction = "STRAIGHT"
        if angle < -DEAD_ZONE_DEG:
            direction = "LEFT"
        elif angle > DEAD_ZONE_DEG:
            direction = "RIGHT"
        elif self.keys_held[Key.left] and angle > -RELEASE_ZONE_DEG:
            direction = "STRAIGHT"
        elif self.keys_held[Key.right] and angle < RELEASE_ZONE_DEG:
            direction = "STRAIGHT"

        strength = 0.0
        if direction == "LEFT":
            strength = min(1.0, (abs(angle) - DEAD_ZONE_DEG) / (SOFT_ZONE_DEG - DEAD_ZONE_DEG))
            self._press(Key.left)
            self._release(Key.right)
        elif direction == "RIGHT":
            strength = min(1.0, (abs(angle) - DEAD_ZONE_DEG) / (SOFT_ZONE_DEG - DEAD_ZONE_DEG))
            self._press(Key.right)
            self._release(Key.left)
        else:
            self._release(Key.left)
            self._release(Key.right)

        return angle, direction, strength


class PinchGesture:
    """
    Tracks a thumb-index pinch gesture for a single hand and maps it to a
    held key (Key.up for accelerator, Key.down for brake).

    Stability is achieved via:
      - hysteresis: a different "close" threshold vs "open" threshold, so
        noisy landmark jitter around a single value can't cause flicker.
      - debounce: the new state must be observed for PINCH_DEBOUNCE
        consecutive frames before it is actually applied.
      - grace frames: if the hand disappears from view, the key is only
        released after PINCH_GRACE_FRAMES missing frames (mirrors the
        existing steering GRACE_FRAMES behaviour).
    """

    def __init__(self, key, close_ratio=PINCH_CLOSE_RATIO, open_ratio=PINCH_OPEN_RATIO,
                 debounce_frames=PINCH_DEBOUNCE, grace_frames=PINCH_GRACE_FRAMES):
        self.key             = key
        self.close_ratio     = close_ratio
        self.open_ratio      = open_ratio
        self.debounce_frames = debounce_frames
        self.grace_frames    = grace_frames

        self.active         = False
        self.pending_frames = 0
        self.missing_frames = 0
        self.ratio           = None  # last known pinch ratio, for HUD/fill display

    def update(self, ratio, controller):
        """ratio: current pinch-distance / palm-size, or None if hand not visible."""
        if ratio is None:
            self.missing_frames += 1
            self.pending_frames  = 0
            if self.missing_frames >= self.grace_frames and self.active:
                self.active = False
                controller.release_key(self.key)
            return self.active, self.ratio

        self.missing_frames = 0
        self.ratio           = ratio

        desired = self.active
        if not self.active and ratio <= self.close_ratio:
            desired = True
        elif self.active and ratio >= self.open_ratio:
            desired = False

        if desired != self.active:
            self.pending_frames += 1
            if self.pending_frames >= self.debounce_frames:
                self.active         = desired
                self.pending_frames = 0
                if self.active:
                    controller.press_key(self.key)
                else:
                    controller.release_key(self.key)
        else:
            self.pending_frames = 0

        return self.active, self.ratio

    def fill(self):
        """0..1 value for HUD bar - how "closed" the pinch currently is."""
        if self.ratio is None:
            return 1.0 if self.active else 0.0
        span = self.open_ratio - self.close_ratio
        if span <= 0:
            return 1.0 if self.active else 0.0
        val = (self.open_ratio - self.ratio) / span
        return float(np.clip(val, 0.0, 1.0))

    def reset(self, controller):
        if self.active:
            controller.release_key(self.key)
        self.active         = False
        self.pending_frames = 0
        self.missing_frames = 0
        self.ratio           = None


def draw_steering_wheel(frame, center, angle_deg, direction, strength):
    h, w = frame.shape[:2]
    radius = int(min(w, h) * 0.10)
    cx, cy = center

    color = CLR_NEUTRAL
    if direction == "LEFT":
        color = CLR_LEFT
    elif direction == "RIGHT":
        color = CLR_RIGHT

    # --- drop shadow (softened, slightly larger offset for more depth) ---
    cv2.circle(frame, (cx + 4, cy + 5), radius, (0, 0, 0), 4, lineType=cv2.LINE_AA)
    cv2.circle(frame, (cx + 2, cy + 3), radius, (15, 15, 15), 2, lineType=cv2.LINE_AA)

    # --- outer rim (dark base + colored ring + thin inner highlight) ---
    cv2.circle(frame, (cx, cy), radius, (25, 25, 30), 6, lineType=cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), radius, color, 3, lineType=cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), radius - 4, (255, 255, 255), 1, lineType=cv2.LINE_AA)

    # --- rotating spokes, thickness scales gently with steering strength ---
    spoke_thickness = 2 + int(round(strength * 2))
    for sa in [0, 120, 240]:
        rad = math.radians(sa - angle_deg)
        x1 = int(cx + radius * 0.32 * math.cos(rad))
        y1 = int(cy - radius * 0.32 * math.sin(rad))
        x2 = int(cx + radius * 0.92 * math.cos(rad))
        y2 = int(cy - radius * 0.92 * math.sin(rad))
        # shadow line under the spoke for a subtle 3D look
        cv2.line(frame, (x1 + 1, y1 + 1), (x2 + 1, y2 + 1), (10, 10, 10), spoke_thickness + 1, lineType=cv2.LINE_AA)
        cv2.line(frame, (x1, y1), (x2, y2), color, spoke_thickness, lineType=cv2.LINE_AA)

    # --- rotation marker: a small dot riding the rim to make rotation readable ---
    marker_rad = math.radians(90 - angle_deg)
    mkx = int(cx + radius * 0.92 * math.cos(marker_rad))
    mky = int(cy - radius * 0.92 * math.sin(marker_rad))
    cv2.circle(frame, (mkx, mky), 4, (255, 255, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(frame, (mkx, mky), 4, color, 1, lineType=cv2.LINE_AA)

    # --- center cap (layered for a glossy, modern racing-wheel look) ---
    cv2.circle(frame, (cx, cy), 9, (10, 10, 10), -1, lineType=cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 7, color, -1, lineType=cv2.LINE_AA)
    cv2.circle(frame, (cx - 2, cy - 2), 2, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    if direction != "STRAIGHT":
        start_a = -30 if direction == "RIGHT" else 150
        end_a   =  30 if direction == "RIGHT" else 210
        cv2.ellipse(frame, (cx, cy), (radius, radius), 0, start_a, end_a, color, 5, lineType=cv2.LINE_AA)


def draw_pinch_indicator(frame, thumb_px, index_px, active, color):
    """Small visual feedback line/dot between thumb and index tips."""
    tx, ty = thumb_px
    ix, iy = index_px
    line_color = color if active else (150, 150, 150)
    thickness = 3 if active else 1
    cv2.line(frame, (tx, ty), (ix, iy), line_color, thickness, lineType=cv2.LINE_AA)
    cv2.circle(frame, (tx, ty), 5, line_color, -1, lineType=cv2.LINE_AA)
    cv2.circle(frame, (ix, iy), 5, line_color, -1, lineType=cv2.LINE_AA)


def draw_bar(frame, x, y, w, h, fill_ratio, color, label, active):
    cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 50, 60), -1)
    fill_w = int(w * float(np.clip(fill_ratio, 0.0, 1.0)))
    if fill_w > 0:
        cv2.rectangle(frame, (x, y), (x + fill_w, y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (10, 10, 10), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    status_txt = f"{label} : {'ON' if active else 'OFF'}"
    status_color = color if active else CLR_NEUTRAL
    cv2.putText(frame, status_txt, (x, y - 6), font, 0.42, status_color, 1, lineType=cv2.LINE_AA)


def draw_hud(frame, angle, direction, strength, both_hands_visible, fps,
             accel_active, accel_fill, brake_active, brake_fill):
    h, w = frame.shape[:2]

    panel_h = 170
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - panel_h), (w, h), (10, 10, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # --- steering angle bar (shifted up to make room for throttle/brake bars) ---
    bar_w = int(w * 0.5)
    bar_h = 14
    bar_x = (w - bar_w) // 2
    bar_y = h - 130
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 60), -1)

    mid = bar_x + bar_w // 2
    cv2.rectangle(frame, (mid - 2, bar_y - 4), (mid + 2, bar_y + bar_h + 4), (180, 180, 180), -1)

    fill_len = int((bar_w // 2) * strength)
    if direction == "LEFT" and fill_len > 0:
        cv2.rectangle(frame, (mid - fill_len, bar_y), (mid, bar_y + bar_h), CLR_LEFT, -1)
    elif direction == "RIGHT" and fill_len > 0:
        cv2.rectangle(frame, (mid, bar_y), (mid + fill_len, bar_y + bar_h), CLR_RIGHT, -1)

    font      = cv2.FONT_HERSHEY_SIMPLEX
    dir_color = CLR_LEFT if direction == "LEFT" else (CLR_RIGHT if direction == "RIGHT" else CLR_NEUTRAL)
    cv2.putText(frame, "  <- LEFT",  (bar_x, bar_y - 10),           font, 0.45, CLR_LEFT,  1)
    cv2.putText(frame, "RIGHT ->",   (bar_x + bar_w - 80, bar_y - 10), font, 0.45, CLR_RIGHT, 1)
    cv2.putText(frame, direction,    (mid - 30, bar_y + bar_h + 24), font, 0.8,  dir_color, 2)

    if SHOW_ANGLE:
        cv2.putText(frame, f"{angle:+.1f} deg", (bar_x, bar_y + bar_h + 24), font, 0.5, CLR_TEXT, 1)

    cv2.putText(frame, f"FPS: {fps:.0f}", (w - 90, 30), font, 0.55, CLR_ACCENT, 1)

    status       = "BOTH HANDS DETECTED" if both_hands_visible else "SHOW BOTH HANDS"
    status_color = (60, 220, 60) if both_hands_visible else (0, 80, 255)
    cv2.putText(frame, status, (10, 30), font, 0.55, status_color, 1)

    # --- throttle (accelerator) and brake bars, side by side at the bottom ---
    small_bar_w = int(w * 0.32)
    small_bar_h = 16
    gap         = 24
    total_w     = small_bar_w * 2 + gap
    start_x     = (w - total_w) // 2
    small_bar_y = h - 40

    draw_bar(frame, start_x, small_bar_y, small_bar_w, small_bar_h,
              accel_fill, CLR_THROTTLE, "ACCELERATOR", accel_active)
    draw_bar(frame, start_x + small_bar_w + gap, small_bar_y, small_bar_w, small_bar_h,
              brake_fill, CLR_BRAKE, "BRAKE", brake_active)

    draw_steering_wheel(frame, (w - 80, h - 80), angle, direction, strength)


def draw_hand_connection(frame, lw, rw):
    lx, ly = lw
    rx, ry = rw
    cv2.line(frame, (lx, ly), (rx, ry), (30, 100, 200), 8)
    cv2.line(frame, (lx, ly), (rx, ry), CLR_ACCENT, 2)
    cv2.circle(frame, (lx, ly), 10, CLR_HAND_L, -1)
    cv2.circle(frame, (rx, ry), 10, CLR_HAND_R, -1)
    cv2.circle(frame, (lx, ly), 13, CLR_HAND_L, 2)
    cv2.circle(frame, (rx, ry), 13, CLR_HAND_R, 2)
    mx = (lx + rx) // 2
    my = (ly + ry) // 2
    cv2.circle(frame, (mx, my), 7, CLR_WHEEL, -1)


def main():
    backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(CAMERA_INDEX, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        print("  -> On macOS: System Settings > Privacy & Security > Camera")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    controller     = SteeringController()
    accel_gesture  = PinchGesture(Key.up)     # RIGHT hand pinch -> accelerator
    brake_gesture  = PinchGesture(Key.down)   # LEFT hand pinch  -> brake

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=0,
        min_detection_confidence=MIN_DETECTION_CONF,
        min_tracking_confidence=MIN_TRACKING_CONF,
    )

    conn_style     = mp_drawing.DrawingSpec(color=(80, 80, 100), thickness=1)
    landmark_style = mp_drawing.DrawingSpec(color=(200, 200, 255), thickness=1, circle_radius=2)

    prev_time    = time.time()
    angle        = 0.0
    direction    = "STRAIGHT"
    strength     = 0.0
    lost_frames  = 0

    print("=" * 50)
    print("  Virtual Steering Wheel  |  Press Q to quit")
    print("  Steering : both wrists")
    print("  Accelerate : RIGHT hand pinch (thumb + index)")
    print("  Brake      : LEFT hand pinch (thumb + index)")
    print("=" * 50)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            if FLIP_CAMERA:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            both_visible = False
            hand_data    = {}

            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    label = handedness.classification[0].label

                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS, landmark_style, conn_style)

                    lm         = hand_landmarks.landmark
                    wrist      = lm[0]
                    thumb_tip  = lm[4]
                    index_tip  = lm[8]
                    middle_mcp = lm[9]

                    wx, wy = int(wrist.x * w), int(wrist.y * h)
                    tx, ty = int(thumb_tip.x * w), int(thumb_tip.y * h)
                    ix, iy = int(index_tip.x * w), int(index_tip.y * h)
                    mmx, mmy = int(middle_mcp.x * w), int(middle_mcp.y * h)

                    # normalize pinch distance by palm size so it stays stable
                    # regardless of how close/far the hand is from the camera
                    palm_size   = _dist((wx, wy), (mmx, mmy))
                    pinch_dist  = _dist((tx, ty), (ix, iy))
                    pinch_ratio = (pinch_dist / palm_size) if palm_size > 1e-6 else 999.0

                    hand_data[label] = {
                        "wrist_n":     (wrist.x, wrist.y),
                        "wrist_px":    (wx, wy),
                        "thumb_px":    (tx, ty),
                        "index_px":    (ix, iy),
                        "pinch_ratio": pinch_ratio,
                    }

                if "Left" in hand_data and "Right" in hand_data:
                    both_visible = True
                    lost_frames  = 0
                    lw = hand_data["Left"]["wrist_n"]
                    rw = hand_data["Right"]["wrist_n"]
                    lx_px, ly_px = hand_data["Left"]["wrist_px"]
                    rx_px, ry_px = hand_data["Right"]["wrist_px"]

                    draw_hand_connection(frame, (lx_px, ly_px), (rx_px, ry_px))
                    angle, direction, strength = controller.update(lw, rw)
                else:
                    lost_frames += 1
                    if lost_frames >= GRACE_FRAMES:
                        controller.release_steering()
                        angle, direction, strength = 0.0, "STRAIGHT", 0.0
            else:
                lost_frames += 1
                if lost_frames >= GRACE_FRAMES:
                    controller.release_steering()
                    angle, direction, strength = 0.0, "STRAIGHT", 0.0

            # --- Accelerator (RIGHT hand) / Brake (LEFT hand) run independently
            # of the steering-pair check above, so they keep working even if
            # only one hand of the steering pair happens to be visible. ---
            right_ratio = hand_data.get("Right", {}).get("pinch_ratio")
            left_ratio  = hand_data.get("Left", {}).get("pinch_ratio")

            accel_active, _ = accel_gesture.update(right_ratio, controller)
            brake_active, _ = brake_gesture.update(left_ratio, controller)

            if "Right" in hand_data:
                draw_pinch_indicator(frame, hand_data["Right"]["thumb_px"], hand_data["Right"]["index_px"],
                                      accel_active, CLR_THROTTLE)
            if "Left" in hand_data:
                draw_pinch_indicator(frame, hand_data["Left"]["thumb_px"], hand_data["Left"]["index_px"],
                                      brake_active, CLR_BRAKE)

            now       = time.time()
            fps       = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            draw_hud(frame, angle, direction, strength, both_visible, fps,
                     accel_active, accel_gesture.fill(), brake_active, brake_gesture.fill())
            cv2.imshow("Virtual Steering Wheel", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break

    finally:
        controller.release_all()
        accel_gesture.reset(controller)
        brake_gesture.reset(controller)
        hands.close()
        cap.release()
        cv2.destroyAllWindows()
        print("\n[INFO] Stopped. All keys released.")


if __name__ == "__main__":
    main()