from pathlib import Path

import cv2
import numpy as np

from config import (
    FACE_DETECTION_CONFIDENCE,
    FACE_GUIDE_HEIGHT,
    FACE_GUIDE_WIDTH,
    FACE_GUIDE_X,
    FACE_GUIDE_Y,
    FACE_HORIZONTAL_DEAD_ZONE,
    FACE_NMS_THRESHOLD,
    FACE_TOO_CLOSE_RATIO,
    FACE_TOO_FAR_RATIO,
    FACE_VERTICAL_DEAD_ZONE,
)


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_CONFIG_PATH = MODEL_DIR / "deploy.prototxt"
MODEL_WEIGHTS_PATH = MODEL_DIR / "res10_300x300_ssd_iter_140000.caffemodel"


def _intersection_over_union(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    intersection_left = max(ax, bx)
    intersection_top = max(ay, by)
    intersection_right = min(ax + aw, bx + bw)
    intersection_bottom = min(ay + ah, by + bh)

    intersection_width = max(0, intersection_right - intersection_left)
    intersection_height = max(0, intersection_bottom - intersection_top)
    intersection_area = intersection_width * intersection_height
    union_area = aw * ah + bw * bh - intersection_area

    if union_area <= 0:
        return 0.0
    return intersection_area / float(union_area)


def _non_max_suppression(boxes, confidences, threshold):
    remaining = sorted(
        range(len(boxes)),
        key=lambda index: confidences[index],
        reverse=True,
    )
    selected = []

    while remaining:
        current = remaining.pop(0)
        selected.append(current)
        remaining = [
            index
            for index in remaining
            if _intersection_over_union(boxes[current], boxes[index]) <= threshold
        ]

    return selected


class FaceDetector:
    def __init__(self):
        if not MODEL_CONFIG_PATH.exists() or not MODEL_WEIGHTS_PATH.exists():
            raise RuntimeError("Face detector model files are missing")

        self.network = cv2.dnn.readNetFromCaffe(
            str(MODEL_CONFIG_PATH),
            str(MODEL_WEIGHTS_PATH),
        )

    def detect(self, frame):
        frame_height, frame_width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0),
        )

        self.network.setInput(blob)
        output = self.network.forward()

        boxes = []
        confidences = []

        for index in range(output.shape[2]):
            confidence = float(output[0, 0, index, 2])
            if confidence < FACE_DETECTION_CONFIDENCE:
                continue

            coordinates = output[0, 0, index, 3:7] * np.array([
                frame_width,
                frame_height,
                frame_width,
                frame_height,
            ])
            x1, y1, x2, y2 = coordinates.astype("int")

            x1 = max(0, min(frame_width - 1, x1))
            y1 = max(0, min(frame_height - 1, y1))
            x2 = max(x1 + 1, min(frame_width, x2))
            y2 = max(y1 + 1, min(frame_height, y2))

            boxes.append([x1, y1, x2 - x1, y2 - y1])
            confidences.append(confidence)

        if not boxes:
            return []

        indices = _non_max_suppression(
            boxes,
            confidences,
            FACE_NMS_THRESHOLD,
        )

        detections = []
        for raw_index in indices:
            box = boxes[raw_index]
            x, y, width, height = box
            face_region = frame[y:y + height, x:x + width]

            sharpness = 0.0
            if face_region.size:
                gray_face = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
                sharpness = float(cv2.Laplacian(gray_face, cv2.CV_64F).var())

            detections.append({
                "x": x,
                "y": y,
                "width": width,
                "height": height,
                "confidence": confidences[raw_index],
                "sharpness": sharpness,
            })

        detections.sort(
            key=lambda item: item["width"] * item["height"],
            reverse=True,
        )
        return detections


def analyze_faces(detections, frame_shape):
    frame_height, frame_width = frame_shape[:2]
    guide_center_x = FACE_GUIDE_X + FACE_GUIDE_WIDTH / 2.0
    guide_center_y = FACE_GUIDE_Y + FACE_GUIDE_HEIGHT / 2.0

    mirrored_faces = []
    for detection in detections:
        normalized_width = detection["width"] / float(frame_width)
        normalized_height = detection["height"] / float(frame_height)
        normalized_x = detection["x"] / float(frame_width)
        normalized_y = detection["y"] / float(frame_height)

        mirrored_faces.append({
            "x": 1.0 - normalized_x - normalized_width,
            "y": normalized_y,
            "width": normalized_width,
            "height": normalized_height,
            "confidence": detection["confidence"],
            "sharpness": detection["sharpness"],
        })

    result = {
        "state": "no_face",
        "message": "가이드 안에 얼굴을 맞춰주세요",
        "ready": False,
        "faces": mirrored_faces,
        "face_count": len(mirrored_faces),
        "vertical_error": 0.0,
        "horizontal_error": 0.0,
        "distance_ratio": 0.0,
        "sharpness": 0.0,
    }

    if not mirrored_faces:
        return result

    if len(mirrored_faces) > 1:
        result["state"] = "multiple_faces"
        result["message"] = "한 명만 화면에 들어와 주세요"
        return result

    face = mirrored_faces[0]
    face_center_x = face["x"] + face["width"] / 2.0
    face_center_y = face["y"] + face["height"] / 2.0
    horizontal_error = face_center_x - guide_center_x
    vertical_error = face_center_y - guide_center_y
    distance_ratio = face["height"] / FACE_GUIDE_HEIGHT

    result.update({
        "horizontal_error": horizontal_error,
        "vertical_error": vertical_error,
        "distance_ratio": distance_ratio,
        "sharpness": face["sharpness"],
    })

    clipping_margin = 0.02
    is_clipped = (
        face["x"] <= clipping_margin
        or face["y"] <= clipping_margin
        or face["x"] + face["width"] >= 1.0 - clipping_margin
        or face["y"] + face["height"] >= 1.0 - clipping_margin
    )

    if is_clipped:
        result["state"] = "clipped"
        result["message"] = "얼굴 전체가 보이도록 위치를 조정해 주세요"
    elif distance_ratio > FACE_TOO_CLOSE_RATIO:
        result["state"] = "too_close"
        result["message"] = "조금 뒤로 이동해 주세요"
    elif distance_ratio < FACE_TOO_FAR_RATIO:
        result["state"] = "too_far"
        result["message"] = "조금 가까이 이동해 주세요"
    elif horizontal_error < -FACE_HORIZONTAL_DEAD_ZONE:
        result["state"] = "move_right"
        result["message"] = "오른쪽으로 이동해 주세요"
    elif horizontal_error > FACE_HORIZONTAL_DEAD_ZONE:
        result["state"] = "move_left"
        result["message"] = "왼쪽으로 이동해 주세요"
    elif abs(vertical_error) > FACE_VERTICAL_DEAD_ZONE:
        result["state"] = "adjusting_tilt"
        result["message"] = "카메라 각도를 조정하고 있습니다"
    else:
        result["state"] = "ready"
        result["message"] = "위치 확인 중입니다"
        result["ready"] = True

    return result
