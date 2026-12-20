import cv2
import numpy as np
from app.config import VIDEO_WIDTH, VIDEO_HEIGHT

class WorldSimulator:
    # Temporary visual scene. Replace/integrate with Member 2's model later.
    VALID_ACTIONS = {"NOOP", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT"}

    def __init__(self):
        self.action = "NOOP"
        self.x = VIDEO_WIDTH // 2
        self.y = VIDEO_HEIGHT // 2
        self.angle = 0
        self.frame_no = 0

    def set_action(self, action):
        self.action = action if action in self.VALID_ACTIONS else "NOOP"

    def step(self, action):
        self.set_action(action)
        return self.render()

    def render(self):
        self.frame_no += 1
        if self.action == "MOVE_FORWARD":
            self.y = max(70, self.y - 3)
        elif self.action == "MOVE_BACKWARD":
            self.y = min(VIDEO_HEIGHT - 30, self.y + 3)
        elif self.action == "TURN_LEFT":
            self.angle -= 5
        elif self.action == "TURN_RIGHT":
            self.angle += 5

        image = np.zeros((VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=np.uint8)
        image[:] = (28, 25, 39)
        cv2.rectangle(image, (0, 205), (VIDEO_WIDTH, VIDEO_HEIGHT), (48, 55, 42), -1)
        for x in range(0, VIDEO_WIDTH, 40):
            cv2.line(image, (x, 205), (VIDEO_WIDTH // 2, VIDEO_HEIGHT), (75, 82, 65), 1)
        for y in range(220, VIDEO_HEIGHT, 35):
            cv2.line(image, (0, y), (VIDEO_WIDTH, y), (75, 82, 65), 1)

        offset = (self.frame_no * 2) % 70
        cv2.rectangle(image, (70, 115 + offset // 4), (145, 205), (170, 105, 65), -1)
        cv2.rectangle(image, (430, 125 - offset // 5), (520, 205), (75, 125, 180), -1)
        cv2.circle(image, (335, 150), 22, (80, 180, 210), -1)
        cv2.circle(image, (self.x, self.y), 13, (80, 220, 130), -1)
        import math
        angle = math.radians(self.angle - 90)
        tip = (int(self.x + 30 * math.cos(angle)), int(self.y + 30 * math.sin(angle)))
        cv2.arrowedLine(image, (self.x, self.y), tip, (230, 245, 235), 4, tipLength=0.35)
        cv2.putText(image, "WORLDFORGE - DEMO SIMULATOR", (18, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2)
        cv2.putText(image, f"ACTION: {self.action}", (18, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 220, 255), 1)
        cv2.putText(image, f"FRAME: {self.frame_no}", (18, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
        return image
