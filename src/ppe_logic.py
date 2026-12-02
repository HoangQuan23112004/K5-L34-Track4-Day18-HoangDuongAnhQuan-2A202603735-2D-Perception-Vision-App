"""Logic nghiệp vụ an toàn công trường cho SafeSite PPE Guard.

Thực hiện:
- Phân loại đối tượng: PPE đạt chuẩn, Vi phạm (thiếu bảo hộ), Người.
- Tính điểm tuân thủ an toàn (Safety Score 0-100%) và mức cảnh báo.
- Bộ lọc chống nhấp nháy cảnh báo trên video (Temporal Debounce qua N frame liên tiếp).
- Vẽ trực quan hóa box + thanh trạng thái an toàn lên ảnh/video.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

VIOLATION_WEIGHTS = {
    "no_helmet": 2.0,
    "no_vest": 1.5,
    "no_goggle": 1.2,
    "no_goggles": 1.2,
    "no_gloves": 1.0,
    "no_boots": 1.0,
}

VIOLATION_LABELS_VI = {
    "no_helmet": "Thiếu mũ bảo hộ",
    "no_vest": "Thiếu áo phản quang",
    "no_goggle": "Thiếu kính bảo hộ",
    "no_goggles": "Thiếu kính bảo hộ",
    "no_gloves": "Thiếu găng tay bảo hộ",
    "no_boots": "Thiếu giày bảo hộ",
}

PPE_CLASSES = {"helmet", "vest", "gloves", "boots", "goggles", "goggle"}


def normalize_name(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def classify_role(class_name: str) -> str:
    low = normalize_name(class_name)
    if low.startswith("no_") or "missing" in low or "without" in low:
        return "violation"
    if low in PPE_CLASSES:
        return "ppe"
    if low == "person":
        return "person"
    return "other"


@dataclass
class Detection:
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]
    role: str = ""

    def __post_init__(self) -> None:
        if not self.role:
            self.role = classify_role(self.class_name)


@dataclass
class SafetySummary:
    status: str  # "AN TOÀN" | "CẢNH BÁO" | "NGUY HIỂM"
    score: int
    person_count: int
    ppe_counts: dict[str, int] = field(default_factory=dict)
    violation_counts: dict[str, int] = field(default_factory=dict)
    recommendations: list[str] = field(default_factory=list)

    @property
    def total_violations(self) -> int:
        return sum(self.violation_counts.values())

    @property
    def total_ppe(self) -> int:
        return sum(self.ppe_counts.values())


def analyze_detections(detections: list[Detection]) -> SafetySummary:
    ppe_counter: Counter[str] = Counter()
    viol_counter: Counter[str] = Counter()
    person_count = 0

    for det in detections:
        norm = normalize_name(det.class_name)
        if det.role == "ppe":
            ppe_counter[norm] += 1
        elif det.role == "violation":
            viol_counter[norm] += 1
        elif det.role == "person":
            person_count += 1

    total_ppe = sum(ppe_counter.values())
    total_viol = sum(viol_counter.values())
    weighted_viol = sum(VIOLATION_WEIGHTS.get(k, 1.0) * v for k, v in viol_counter.items())

    if total_ppe + total_viol == 0:
        score = 100
    else:
        score = int(round(100.0 * total_ppe / (total_ppe + weighted_viol)))
        score = max(0, min(100, score))

    has_critical = viol_counter.get("no_helmet", 0) > 0
    if has_critical or total_viol >= 2:
        status = "NGUY HIỂM"
    elif total_viol == 1:
        status = "CẢNH BÁO"
    else:
        status = "AN TOÀN"

    recommendations = []
    for v_name, count in viol_counter.most_common():
        vi_text = VIOLATION_LABELS_VI.get(v_name, f"Vi phạm {v_name}")
        recommendations.append(f"{vi_text} ({count} trường hợp) — yêu cầu bổ sung ngay trước khi vào khu vực thi công.")
    if not recommendations:
        recommendations.append("Không phát hiện vi phạm bảo hộ lao động trong khung hình.")

    return SafetySummary(
        status=status,
        score=score,
        person_count=person_count,
        ppe_counts=dict(ppe_counter),
        violation_counts=dict(viol_counter),
        recommendations=recommendations,
    )


class TemporalAlertFilter:
    """Chỉ kích hoạt cảnh báo đỏ khi vi phạm xuất hiện liên tiếp >= min_frames frame."""

    def __init__(self, min_frames: int = 5) -> None:
        self.min_frames = max(1, int(min_frames))
        self.streak = 0
        self.alert_active = False
        self.alert_events = 0

    def update(self, has_violation: bool) -> bool:
        if has_violation:
            self.streak += 1
            if self.streak >= self.min_frames and not self.alert_active:
                self.alert_active = True
                self.alert_events += 1
        else:
            self.streak = 0
            self.alert_active = False
        return self.alert_active


def extract_detections(yolo_result) -> list[Detection]:
    """Chuyển đổi Ultralytics Result sang danh sách Detection chuẩn."""
    detections: list[Detection] = []
    if yolo_result.boxes is None or len(yolo_result.boxes) == 0:
        return detections
    names = yolo_result.names
    xyxys = yolo_result.boxes.xyxy.cpu().numpy()
    clss = yolo_result.boxes.cls.cpu().numpy().astype(int)
    confs = yolo_result.boxes.conf.cpu().numpy()
    for xyxy, cls_id, conf in zip(xyxys, clss, confs):
        cname = names[int(cls_id)]
        detections.append(
            Detection(
                class_name=cname,
                confidence=float(conf),
                xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
            )
        )
    return detections


def annotate_frame(
    image_bgr: np.ndarray,
    detections: list[Detection],
    summary: SafetySummary,
    alert_override: bool | None = None,
) -> np.ndarray:
    """Vẽ box phân màu theo vai trò và thanh trạng thái an toàn ở đỉnh khung hình."""
    canvas = image_bgr.copy()
    color_map = {
        "violation": (30, 30, 235),  # Đỏ
        "ppe": (40, 185, 65),        # Xanh lá
        "person": (220, 150, 30),    # Xanh dương
        "other": (160, 160, 160),    # Xám
    }

    for det in detections:
        x1, y1, x2, y2 = map(int, det.xyxy)
        color = color_map.get(det.role, (160, 160, 160))
        thickness = 3 if det.role == "violation" else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(canvas, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(canvas, label, (x1 + 3, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # Banner trạng thái ở phía trên
    is_alert = alert_override if alert_override is not None else (summary.total_violations > 0)
    if is_alert and summary.status == "NGUY HIỂM":
        banner_color = (20, 20, 200)
        status_ascii = "DANGER"
    elif is_alert:
        banner_color = (0, 140, 235)
        status_ascii = "WARNING"
    else:
        banner_color = (30, 140, 50)
        status_ascii = "SAFE"

    banner_text = (
        f"STATUS: {status_ascii} | Safety Score: {summary.score}% | "
        f"Violations: {summary.total_violations} | PPE: {summary.total_ppe}"
    )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 38), banner_color, -1)
    cv2.putText(canvas, banner_text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return canvas
