"""Camera-based property photo analysis and value estimation for user accounts."""

from __future__ import annotations

import hashlib
from io import BytesIO
from math import ceil
from PIL import Image
import streamlit as st

from image_valuation_model import (
    CITY_BASELINES,
    estimate_property_value_from_image,
)
from proptech_features import format_indian_rupees
from vision_module import (
    _load_model,
    _open_image,
    _quality_signals,
    _room_type,
    analyze_land_images,
)

MAX_IMAGE_FILE_SIZE_MB = 15
CONFIDENCE_UNCERTAINTY_THRESHOLD = 0.20


def validate_image_file(uploaded_file) -> tuple[bool, str, dict | None]:
    """
    Strict validation of uploaded photo:
    - Verifies file size limit
    - Validates image headers and decodability with PIL
    - Checks minimum image dimensions (64x64)
    Returns (is_valid, error_message, image_metadata).
    """
    if uploaded_file is None:
        return False, "No file provided.", None

    file_bytes = uploaded_file.getvalue()
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_IMAGE_FILE_SIZE_MB:
        return (
            False,
            f"Image file size ({size_mb:.2f} MB) exceeds maximum allowed limit of {MAX_IMAGE_FILE_SIZE_MB} MB.",
            None,
        )

    try:
        img = Image.open(BytesIO(file_bytes))
        img.verify()

        img = Image.open(BytesIO(file_bytes))
        width, height = img.size

        if width < 64 or height < 64:
            return (
                False,
                f"Image resolution ({width}x{height}) is too low for neural network analysis. Minimum required is 64x64 pixels.",
                None,
            )

        metadata = {
            "format": img.format or "Unknown",
            "width": width,
            "height": height,
            "mode": img.mode,
            "size_kb": len(file_bytes) / 1024,
            "aspect_ratio": f"{width}:{height} ({round(width / max(1, height), 2)})",
        }
        return True, "", metadata

    except Exception as e:
        return (
            False,
            f"Invalid or corrupted image file: {e}. Please ensure the file is an intact JPG, PNG, or WEBP photo.",
            None,
        )


def analyze_single_photo(image_bytes: bytes) -> dict:
    """
    Execute AI analysis pipeline on image bytes using the existing ResNet-18 model:
    - Extracts ResNet-18 top-5 predictions and exact softmax probability scores
    - Determines room category using the project's room-type heuristics
    - Measures photo quality, brightness, sharpness, and finish score
    - Evaluates uncertainty based on top prediction confidence and room clarity
    """
    try:
        import torch

        model, preprocess, categories = _load_model()
        if model is None or preprocess is None or categories is None:
            raise RuntimeError("ResNet model not loaded")

        photo = _open_image(image_bytes)
        tensor = preprocess(photo).unsqueeze(0)

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            topk = torch.topk(probs, 5)
            top_indices = topk.indices.tolist()
            top_probs = topk.values.tolist()

        top_predictions = [
            {"label": categories[idx], "confidence_pct": round(prob * 100, 2)}
            for idx, prob in zip(top_indices, top_probs)
        ]

    except Exception as e:
        raise RuntimeError(f"Neural inference error: {e}")

    labels = [p["label"] for p in top_predictions]
    room_type = _room_type(labels)

    quality, brightness, sharpness, finish_score = _quality_signals(photo)
    stars = max(1, min(5, ceil(quality / 20)))

    uncertainty_reasons = []
    is_confidence_low = (
        top_predictions
        and (top_predictions[0]["confidence_pct"] / 100.0) < CONFIDENCE_UNCERTAINTY_THRESHOLD
    )
    is_room_unclear = room_type == "Room type unclear"

    if is_confidence_low:
        uncertainty_reasons.append(
            f"Top object prediction confidence is only {top_predictions[0]['confidence_pct']}% (below {int(CONFIDENCE_UNCERTAINTY_THRESHOLD*100)}% threshold)."
        )
    if is_room_unclear:
        uncertainty_reasons.append(
            "Visual features did not definitively match standard residential room definitions (Kitchen, Bedroom, Bathroom, Living room, Dining room, Landscape, Exterior)."
        )

    land_cues = None
    if room_type in {"Open land / landscape", "Exterior"}:
        try:
            land_analysis = analyze_land_images([image_bytes])
            land_cues = land_analysis.get("land_visual_cues")
        except Exception:
            land_cues = None

    return {
        "room_type": room_type,
        "top_predictions": top_predictions,
        "primary_label": top_predictions[0]["label"] if top_predictions else "Unknown",
        "primary_confidence_pct": top_predictions[0]["confidence_pct"] if top_predictions else 0.0,
        "quality_score": round(quality, 1),
        "stars": stars,
        "brightness": round(brightness, 2),
        "sharpness": round(sharpness, 4),
        "finish_score": round(finish_score, 2),
        "is_uncertain": bool(uncertainty_reasons),
        "uncertainty_reasons": uncertainty_reasons,
        "land_cues": land_cues,
    }


def render_photo_analysis_ui():
    """Capture a property image and estimate its value from the photo."""
    st.markdown(
        """
        <div style="background: linear-gradient(135deg, #0f172a, #1e293b); padding: 22px 26px; border-radius: 16px; border: 1px solid rgba(59, 130, 246, 0.35); margin-bottom: 22px;">
            <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;">
                <div>
                    <h2 style="margin: 0; color: #f8fafc; font-size: 1.6rem; font-weight: 700;">
                        📸 Property Photo Valuation
                    </h2>
                    <p style="margin: 6px 0 0 0; color: #94a3b8; font-size: 0.95rem;">
                        Take a live photo, enter the basic property details, and get an estimated value.
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    camera_img = st.camera_input(
        "Take a live photo of the property",
        key="user_photo_camera_input",
    )
    if camera_img is None:
        st.info("Use your camera to capture a property image before starting the estimate.")
        st.session_state.pop("latest_image_valuation_result", None)
        return

    is_valid, error_message, _ = validate_image_file(camera_img)
    if not is_valid:
        st.error(error_message)
        st.session_state.pop("latest_image_valuation_result", None)
        return

    selected_image_bytes = camera_img.getvalue()
    image_signature = hashlib.sha256(selected_image_bytes).hexdigest()
    st.image(selected_image_bytes, caption="Captured property photo", use_container_width=True)

    # ---------------------------------------------------------
    # Section: Preview & Property Valuation Parameters
    # ---------------------------------------------------------
    st.markdown("#### Property details")
    param_c1, param_c2 = st.columns(2)
    with param_c1:
        val_area = st.number_input(
            "Property area (sq.ft.)",
            min_value=300,
            max_value=15000,
            value=1500,
            step=50,
            key="val_input_area_sqft",
        )
        val_city = st.selectbox(
            "City",
            list(CITY_BASELINES.keys()),
            index=0,
            key="val_input_city",
        )
    with param_c2:
        val_bhk = st.selectbox(
            "Bedrooms",
            [1, 2, 3, 4, 5],
            index=2,
            key="val_input_bhk",
        )

    run_eval_btn = st.button(
        "Estimate property value",
        type="primary",
        use_container_width=True,
        key="btn_run_image_valuation",
    )
    analysis_signature = f"{image_signature}:{val_area}:{val_city}:{val_bhk}"

    if run_eval_btn:
        with st.spinner("Analyzing the captured photo and estimating property value..."):
            try:
                neural_analysis = analyze_single_photo(selected_image_bytes)
                val_res = estimate_property_value_from_image(
                    image_bytes=selected_image_bytes,
                    area_sqft=float(val_area),
                    city=val_city,
                    target_bedrooms=val_bhk,
                )
                st.session_state["latest_image_valuation_result"] = {
                    "neural": neural_analysis,
                    "valuation": val_res,
                    "signature": analysis_signature,
                }
            except Exception as error:
                st.session_state.pop("latest_image_valuation_result", None)
                st.error(f"Photo analysis failed: {error}")
                return

    res = st.session_state.get("latest_image_valuation_result")
    if res and res.get("signature") == analysis_signature:
                v = res["valuation"]
                n = res["neural"]

                st.markdown("---")
                st.markdown("### 🏆 AI Computer Vision Valuation & Condition Appraisal")

                # Top Valuation Banner
                est_inr_fmt = format_indian_rupees(v["estimated_total_inr"])
                lower_inr_fmt = format_indian_rupees(v["lower_bound_inr"])
                upper_inr_fmt = format_indian_rupees(v["upper_bound_inr"])

                st.markdown(
                    f"""
                    <div style="background: linear-gradient(135deg, rgba(16, 185, 129, 0.12), rgba(6, 78, 59, 0.35)); padding: 24px; border-radius: 16px; border: 2px solid #10b981; margin-bottom: 24px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px;">
                            <div>
                                <span style="background: {v['badge_color']}; color: #ffffff; padding: 4px 12px; border-radius: 99px; font-size: 0.8rem; font-weight: 700; text-transform: uppercase;">
                                    {v['condition_grade']}
                                </span>
                                <h1 style="margin: 10px 0 4px 0; color: #f8fafc; font-size: 2.4rem; font-weight: 800;">
                                    {est_inr_fmt}
                                </h1>
                                <div style="color: #cbd5e1; font-size: 0.95rem;">
                                    Estimated range: <strong>{lower_inr_fmt}</strong> — <strong>{upper_inr_fmt}</strong>
                                </div>
                            </div>
                            <div style="text-align: right; background: rgba(15, 23, 42, 0.6); padding: 14px 20px; border-radius: 12px; border: 1px solid rgba(255, 255, 255, 0.1);">
                                <div style="color: #94a3b8; font-size: 0.82rem; text-transform: uppercase; font-weight: 600;">Estimated Rate</div>
                                <div style="color: #60a5fa; font-size: 1.6rem; font-weight: 700;">₹{v['predicted_price_per_sqft']:,.0f} <span style="font-size: 0.85rem; color: #94a3b8;">/ sq.ft.</span></div>
                                <div style="color: {'#34d399' if v['visual_multiplier_pct'] >= 0 else '#f87171'}; font-size: 0.82rem; margin-top: 4px; font-weight: 600;">
                                    {'+' if v['visual_multiplier_pct'] >= 0 else ''}{v['visual_multiplier_pct']}% Visual Condition Impact
                                </div>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                value_columns = st.columns(3)
                value_columns[0].metric("Property condition", v["condition_grade"])
                value_columns[1].metric("Photo clarity", f"{n['quality_score']}/100")
                value_columns[2].metric(
                    "Estimated rate",
                    f"{format_indian_rupees(v['predicted_price_per_sqft'])}/sq.ft.",
                )
                if n["is_uncertain"]:
                    st.caption(
                        "The image was difficult to classify. Treat this estimate as "
                        "indicative and confirm it with a local property professional."
                    )
                else:
                    st.caption(
                        "Image-based estimate only; actual value depends on location, "
                        "property condition, and current market conditions."
                    )
