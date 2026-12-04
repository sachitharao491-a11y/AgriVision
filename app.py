"""Streamlit user interface for AgriVision AI."""

from pathlib import Path
import sys

import streamlit as st

# Keep ``streamlit run app.py`` working from a fresh checkout on Windows.
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agrivision.inference import display_class_name, load_rgb_image, predict_image  # noqa: E402
from agrivision.streamlit_runtime import get_model  # noqa: E402



st.set_page_config(page_title="AgriVision AI", page_icon="\U0001F33F", layout="centered")
st.markdown(
    """
    <style>
    .stApp { background: #f5f8f3; }
    [data-testid="stHeader"] { background: rgba(245,248,243,0); }
    .hero { padding: 1.3rem 1.5rem; border-radius: 16px; background: #e7f1e4; }
    .hero h1 { color: #183d2b; margin: 0; }
    .muted { color: #506456; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><h1>AgriVision AI</h1>'
    '<p class="muted">AI-Based Tomato Leaf Disease Detection</p></div>',
    unsafe_allow_html=True,
)
st.write(
    "Upload a clear tomato leaf photograph to view the categories produced by "
    "the trained MobileNetV2 model."
)

upload = st.file_uploader("Choose a tomato leaf image", type=["jpg", "jpeg", "png"])
if upload is not None:
    if upload.size == 0:
        st.error("The selected file is empty. Choose a JPG, JPEG, or PNG image.")
    elif upload.size > 10 * 1024 * 1024:
        st.error("Image is too large. Maximum upload size is 10 MB.")
    else:
        try:
            image = load_rgb_image(upload.getvalue())
            st.image(image, caption="Uploaded image", width="stretch")
        except ValueError as exc:
            st.error(str(exc))
            image = None

    if upload.size and upload.size <= 10 * 1024 * 1024 and "image" in locals() and image is not None:
        if st.button("Predict", type="primary", width="stretch"):
            try:
                model, classes, transform, device = get_model()
                result = predict_image(image, model, classes, transform, device)
                st.subheader("Prediction")
                st.success(display_class_name(result["predicted_class"]))
                confidence = result["scores"][result["predicted_class"]]
                st.metric("Model confidence (top normalized score)", f"{confidence:.1%}")
                st.subheader("Class scores")
                for class_name, score in result["scores"].items():
                    label = display_class_name(class_name)
                    st.write(f"**{label}** - {score:.1%}")
                    st.progress(score)
                st.info(
                    "These normalized scores are outputs of the model. They are not "
                    "calibrated or guaranteed probabilities that a disease is present."
                )
            except FileNotFoundError as exc:
                st.error(str(exc))
            except (RuntimeError, ValueError) as exc:
                st.error(f"The trained model could not make a prediction: {exc}")

st.divider()
st.caption(
    "For educational support only. Image predictions can be wrong and do not "
    "replace an assessment by a qualified agricultural expert."
)
