import cv2
import threading
from ultralytics import YOLO

# --- MODEL LOADING ---
try:
    MODEL = YOLO("models/best.pt")
except Exception as e:
    print(f"Error loading model in camera.py: {e}")
    MODEL = None


class VideoCamera(object):

    def __init__(self, source=0):
        if MODEL is None:
            raise Exception("YOLO model not loaded")

        self.video = cv2.VideoCapture(source)
        if not self.video.isOpened():
            raise ValueError("Cannot open webcam")

        self.lock = threading.Lock()
        (self.status, self.frame) = self.video.read()

        self.thread = threading.Thread(target=self.update)
        self.thread.daemon = True
        self.thread.start()

    def __del__(self):
        self.video.release()
        cv2.destroyAllWindows()

    def update(self):
        while True:
            (status, frame) = self.video.read()
            with self.lock:
                if status:
                    self.frame = frame
            cv2.waitKey(1)

    def get_frame(self):
        with self.lock:
            if self.frame is None:
                return None
            frame_copy = self.frame.copy()

        # YOLO detection
        results = MODEL.predict(source=frame_copy, imgsz=512, conf=0.25, verbose=False)
        r = results[0]

        annotated_frame = frame_copy.copy()

        expected_classes = ["healthy", "diseased"]

        H, W, _ = annotated_frame.shape
        FRAME_AREA = H * W
        MAX_ALLOWED_AREA_RATIO = 0.20

        leaf_detected = False          # <-- NEW FLAG
        valid_detection_drawn = False  # for drawing after filters

        # ---------------------------
        # 1. Check YOLO for any leaf
        # ---------------------------
        for box in r.boxes:
            cls = int(box.cls[0])
            label = r.names.get(cls, "unknown")

            if label in expected_classes:
                leaf_detected = True  # YOLO recognizes a leaf class

        # -----------------------------------
        # 2. If NO leaf at all → INVALID INPUT
        # -----------------------------------
        if not leaf_detected:
            warning = "INVALID INPUT"
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 1.5
            thickness = 3
            color = (0, 0, 255)

            text_size = cv2.getTextSize(warning, font, scale, thickness)[0]
            text_x = (W - text_size[0]) // 2
            text_y = (H + text_size[1]) // 2

            cv2.putText(
                annotated_frame,
                warning,
                (text_x, text_y),
                font,
                scale,
                color,
                thickness
            )

            ret, jpeg = cv2.imencode('.jpg', annotated_frame)
            return jpeg.tobytes()

        # -----------------------------------
        # 3. A leaf was detected → run filters
        # -----------------------------------
        for box in r.boxes:
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = r.names.get(cls, "unknown")

            if label not in expected_classes:
                continue  # not leaf

            x1, y1, x2, y2 = [int(i) for i in box.xyxy[0]]
            box_area = (x2 - x1) * (y2 - y1)
            area_ratio = box_area / FRAME_AREA

            is_high_confidence = conf >= 0.70
            is_small_enough = area_ratio <= MAX_ALLOWED_AREA_RATIO

            if is_high_confidence and is_small_enough:
                valid_detection_drawn = True

                color = (0, 255, 0) if label == "healthy" else (0, 0, 255)

                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated_frame,
                    f"{label} {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

        # If leaf exists but small/low confidence → still NOT INVALID INPUT
        # Just show nothing on frame

        ret, jpeg = cv2.imencode('.jpg', annotated_frame)
        return jpeg.tobytes()
