"""SafeSite PPE Guard — Ứng dụng Web giám sát an toàn đồ bảo hộ công trường.

Chạy từ gốc repo:
    streamlit run src/app.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from ppe_logic import TemporalAlertFilter, analyze_detections, annotate_frame, extract_detections

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "models" / "final.pt"
DEFAULT_CONF_FILE = ROOT / "models" / "conf.txt"


def load_default_conf() -> float:
    if DEFAULT_CONF_FILE.exists():
        try:
            return float(DEFAULT_CONF_FILE.read_text(encoding="utf-8").strip())
        except ValueError:
            pass
    return 0.30


@st.cache_resource
def load_model(weights_path: str):
    from ultralytics import YOLO

    return YOLO(weights_path)


def render_status_badge(status: str, score: int) -> None:
    if status == "NGUY HIỂM":
        st.error(f"🚨 **{status}** — Điểm tuân thủ an toàn: **{score}/100**")
    elif status == "CẢNH BÁO":
        st.warning(f"⚠️ **{status}** — Điểm tuân thủ an toàn: **{score}/100**")
    else:
        st.success(f"✅ **{status}** — Điểm tuân thủ an toàn: **{score}/100**")


def main() -> None:
    st.set_page_config(page_title="SafeSite PPE Guard", page_icon="🦺", layout="wide")
    st.title("🦺 SafeSite PPE Guard — Giám sát an toàn đồ bảo hộ công trường")
    st.caption(
        "Phát hiện đồ bảo hộ (mũ, áo phản quang, kính, găng tay, giày) và cảnh báo vi phạm, "
        "tính điểm tuân thủ an toàn theo ảnh hoặc video."
    )

    with st.sidebar:
        st.header("⚙️ Cấu hình mô hình")
        weights_str = st.text_input("Đường dẫn trọng số (.pt)", value=str(DEFAULT_WEIGHTS))
        conf_thr = st.slider(
            "Ngưỡng confidence (chốt trên VAL)",
            min_value=0.10,
            max_value=0.90,
            value=load_default_conf(),
            step=0.05,
        )
        imgsz = st.selectbox("Kích thước ảnh suy luận (imgsz)", options=[640, 800], index=0)
        min_alert_frames = st.slider(
            "Video: bật cảnh báo sau N frame liên tiếp",
            min_value=1,
            max_value=15,
            value=5,
            help="Tránh cảnh báo chớp nháy theo từng frame đơn lẻ trên video.",
        )

    weights_path = Path(weights_str)
    if not weights_path.exists():
        st.warning(
            f"Chưa tìm thấy file trọng số tại `{weights_path}`. "
            "Hãy train trên Colab T4 và đặt `best.pt` vào `models/final.pt` trước khi chạy suy luận."
        )
        st.stop()

    model = load_model(str(weights_path))
    tab_img, tab_vid = st.tabs(["🖼️ Kiểm tra Ảnh (Đơn / Hàng loạt)", "🎬 Giám sát Video (Chống nhấp nháy)"])

    with tab_img:
        uploaded_imgs = st.file_uploader(
            "Tải lên một hoặc nhiều ảnh công trường (.jpg, .png)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
        if uploaded_imgs:
            audit_rows = []
            for up in uploaded_imgs:
                pil_img = Image.open(up).convert("RGB")
                bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                res = model.predict(bgr, imgsz=imgsz, conf=conf_thr, verbose=False)[0]
                dets = extract_detections(res)
                summary = analyze_detections(dets)
                annotated_bgr = annotate_frame(bgr, dets, summary)
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                st.subheader(f"📄 {up.name}")
                render_status_badge(summary.status, summary.score)

                c1, c2 = st.columns([2, 1])
                with c1:
                    st.image(annotated_rgb, caption=f"Kết quả kiểm tra ({up.name})", use_container_width=True)
                with c2:
                    st.metric("Điểm an toàn", f"{summary.score}%")
                    st.metric("Số lỗi vi phạm", summary.total_violations)
                    st.metric("Thiết bị đạt chuẩn", summary.total_ppe)
                    st.markdown("**Khuyến nghị xử lý:**")
                    for rec in summary.recommendations:
                        st.markdown(f"- {rec}")

                audit_rows.append(
                    {
                        "file": up.name,
                        "status": summary.status,
                        "safety_score": summary.score,
                        "violations": summary.total_violations,
                        "ppe_detected": summary.total_ppe,
                        "violation_details": ", ".join(f"{k}:{v}" for k, v in summary.violation_counts.items()) or "none",
                    }
                )
                st.divider()

            df = pd.DataFrame(audit_rows)
            st.subheader("📊 Bảng tổng hợp kiểm tra an toàn")
            st.dataframe(df, use_container_width=True)
            st.download_button(
                "⬇️ Tải báo cáo kiểm tra (CSV)",
                data=df.to_csv(index=False).encode("utf-8-sig"),
                file_name="ppe_safety_audit.csv",
                mime="text/csv",
            )

    with tab_vid:
        uploaded_vid = st.file_uploader("Tải lên video công trường (.mp4, .mov, .avi)", type=["mp4", "mov", "avi"])
        if uploaded_vid and st.button("▶️ Chạy giám sát video"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_vid.name).suffix) as tmp_in:
                tmp_in.write(uploaded_vid.read())
                in_path = Path(tmp_in.name)

            cap = cv2.VideoCapture(str(in_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

            out_path = Path(tempfile.mkdtemp()) / "ppe_monitored.mp4"
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

            alert_filter = TemporalAlertFilter(min_frames=min_alert_frames)
            progress = st.progress(0.0)
            frame_idx = 0
            alert_frames = 0

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                res = model.predict(frame, imgsz=imgsz, conf=conf_thr, verbose=False)[0]
                dets = extract_detections(res)
                summary = analyze_detections(dets)
                is_alert = alert_filter.update(summary.total_violations > 0)
                if is_alert:
                    alert_frames += 1
                annotated = annotate_frame(frame, dets, summary, alert_override=is_alert)
                writer.write(annotated)
                progress.progress(min(1.0, frame_idx / total_frames))

            cap.release()
            writer.release()

            st.success(
                f"Hoàn tất phân tích {frame_idx} frame · Số lần kích hoạt cảnh báo (≥{min_alert_frames} frame liên tiếp): "
                f"**{alert_filter.alert_events}** · Tổng frame cảnh báo: **{alert_frames}**."
            )
            st.download_button(
                "⬇️ Tải video kết quả (.mp4)",
                data=out_path.read_bytes(),
                file_name="safesite_ppe_demo.mp4",
                mime="video/mp4",
            )


if __name__ == "__main__":
    main()
