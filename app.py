
import streamlit as st
import subprocess
import sys
import uuid
import re
from pathlib import Path
from PIL import Image

# Project paths
BASE_DIR = Path(__file__).resolve().parent
SCRIPT_PATH = BASE_DIR / "scripts" / "predict_hybrid.py"
UPLOAD_DIR = BASE_DIR / "results" / "uploads"
OUTPUT_DIR = BASE_DIR / "results" / "predictions"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Page configuration
st.set_page_config(
    page_title="AIOT PPE Detection",
    page_icon="🦺",
    layout="wide"
)

# Styling
st.markdown("""
<style>
.main-title {
    font-size: 38px;
    font-weight: 750;
    color: #1976D2;
}
.subtitle {
    color: #888;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">AIOT Construction PPE Detection</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">AI-powered Personal Protective Equipment detection using YOLO11n and ResNet18</div>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("Upload Construction Site Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Display uploaded image
    image_bytes = uploaded_file.getvalue()

    try:
        original_image = Image.open(uploaded_file).convert("RGB")
    except Exception:
        st.error("Invalid image file.")
        st.stop()

    st.subheader("Original Image")
    st.image(original_image, use_container_width=True)

    if st.button("Run PPE Detection", type="primary"):

        # Create unique filenames to avoid overwriting previous uploads
        unique_id = uuid.uuid4().hex[:8]
        extension = Path(uploaded_file.name).suffix.lower()

        input_path = UPLOAD_DIR / f"upload_{unique_id}{extension}"
        output_path = OUTPUT_DIR / f"upload_{unique_id}_hybrid.jpg"

        input_path.write_bytes(image_bytes)

        if not SCRIPT_PATH.exists():
            st.error(f"Prediction script not found: {SCRIPT_PATH}")
            st.stop()

        with st.spinner("Loading AI models and analyzing image..."):

            try:
                result = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPT_PATH),
                        "--source",
                        str(input_path)
                    ],
                    cwd=str(BASE_DIR),
                    capture_output=True,
                    text=True,
                    timeout=300
                )

                if result.returncode != 0:
                    st.error("Prediction failed. Check the error below.")
                    st.code(result.stderr or result.stdout)
                    st.stop()

                if not output_path.exists():
                    st.error(
                        "Prediction completed, but the annotated image "
                        "was not found at the expected location."
                    )
                    st.code(result.stdout)
                    st.stop()

                st.success("PPE detection completed successfully!")

                # Detection count
                match = re.search(
                    r"Total detections:\s*(\d+)",
                    result.stdout
                )
                detection_count = int(match.group(1)) if match else 0

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Total Detections", detection_count)

                with col2:
                    st.metric("Processing Device", "GPU / CUDA")

                st.divider()
                st.subheader("Hybrid Model Results")

                left, right = st.columns(2)

                with left:
                    st.markdown("**Original Image**")
                    st.image(
                        original_image,
                        use_container_width=True
                    )

                with right:
                    st.markdown("**AI Annotated Image**")
                    st.image(
                        str(output_path),
                        use_container_width=True
                    )

                st.subheader("Prediction Details")
                st.code(result.stdout, language="text")

                # Download annotated image
                with open(output_path, "rb") as file:
                    st.download_button(
                        label="Download Annotated Image",
                        data=file.read(),
                        file_name="ppe_detection_result.jpg",
                        mime="image/jpeg"
                    )

                st.info(
                    "This is an AI-assisted detection demonstration. "
                    "Predictions should be verified by a human and must "
                    "not be treated as a safety compliance guarantee."
                )

            except subprocess.TimeoutExpired:
                st.error("Prediction timed out. Try a smaller image.")

            except Exception as error:
                st.error(f"An unexpected error occurred: {error}")

st.divider()

# Existing batch report
st.subheader("Batch Evaluation Report")

report_path = OUTPUT_DIR / "hybrid_batch_report.csv"

if report_path.exists():
    with open(report_path, "rb") as file:
        st.download_button(
            "Download 141-Image Batch Report (CSV)",
            data=file.read(),
            file_name="hybrid_batch_report.csv",
            mime="text/csv"
        )
else:
    st.caption(
        "Run batch inference first to make the batch report available."
    )

st.caption("AIOT Construction PPE Detection | YOLO11n + ResNet18")
