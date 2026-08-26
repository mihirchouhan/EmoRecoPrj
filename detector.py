import cv2
import mediapipe as mp
import numpy as np


class FaceDetector:
    """
    MediaPipe Face Detector

    Returns:
        face_crop : np.ndarray or None
        bbox      : (x1, y1, x2, y2) or None
    """

    def __init__(
        self,
        min_detection_confidence=0.6,
        padding=0.20
    ):
        self.padding = padding

        self.mp_face_detection = mp.solutions.face_detection

        self.detector = self.mp_face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=min_detection_confidence
        )

    def detect_face(self, frame):
        """
        Detect the largest face in the frame.

        Parameters
        ----------
        frame : np.ndarray (BGR)

        Returns
        -------
        face_crop : np.ndarray or None
        bbox      : tuple or None
        """

        if frame is None:
            return None, None

        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.detector.process(rgb)

        if not results.detections:
            return None, None

        largest_area = 0
        best_bbox = None

        for detection in results.detections:

            box = detection.location_data.relative_bounding_box

            x = int(box.xmin * w)
            y = int(box.ymin * h)
            bw = int(box.width * w)
            bh = int(box.height * h)

            area = bw * bh

            if area > largest_area:
                largest_area = area
                best_bbox = (x, y, bw, bh)

        if best_bbox is None:
            return None, None

        x, y, bw, bh = best_bbox

        side = max(bw, bh)

        pad = int(side * self.padding)

        side += 2 * pad

        cx = x + bw // 2
        cy = y + bh // 2

        x1 = cx - side // 2
        y1 = cy - side // 2

        x2 = x1 + side
        y2 = y1 + side

        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(w, x2)
        y2 = min(h, y2)

        face = frame[y1:y2, x1:x2]

        if face.size == 0:
            return None, None

        return face, (x1, y1, x2, y2)

    def close(self):
        self.detector.close()


# ------------------------------------------------------------------

_detector = FaceDetector()


def detect_face(frame):
    """
    Convenience function.

    Example:
        face, bbox = detect_face(frame)
    """
    return _detector.detect_face(frame)