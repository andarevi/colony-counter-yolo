import cv2
import numpy as np
import pandas as pd
import streamlit as st

# ---------- 1. Page setup (must be the first Streamlit call) ----------
st.set_page_config(page_title="Colony Counter", page_icon="🧫", layout="wide")

# Optional: small CSS tweaks for a cleaner "tool" look
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      div[data-testid="stMetricValue"] {font-size: 2.2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧫 Colony Counter")
st.caption("Upload a photo of an agar plate and count colonies automatically.")

# ---------- 2. Sidebar = settings ----------
with st.sidebar:
    st.header("Settings")
    blur = st.slider("Blur (noise removal)", 1, 15, 5, step=2)
    min_area = st.number_input("Min colony area (px)", 1, 5000, 20)
    max_area = st.number_input("Max colony area (px)", 10, 100000, 2000)
    invert = st.checkbox("Colonies are darker than background", value=False)
    plate_mask = st.checkbox("Ignore plate rim (circular mask)", value=True)
    st.divider()
    st.markdown("Made with Streamlit + OpenCV")


# ---------- 3. The actual science (plain Python, no Streamlit) ----------
def count_colonies(img_bgr, blur, min_area, max_area, invert, plate_mask):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (blur, blur), 0)
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray, 0, 255, mode + cv2.THRESH_OTSU)

    if plate_mask:  # keep only the inner 90% of the plate
        h, w = mask.shape
        circle = np.zeros_like(mask)
        cv2.circle(circle, (w // 2, h // 2), int(min(h, w) * 0.45), 255, -1)
        mask = cv2.bitwise_and(mask, circle)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = img_bgr.copy()
    rows = []
    for c in contours:
        area = cv2.contourArea(c)
        if min_area <= area <= max_area:
            (x, y), r = cv2.minEnclosingCircle(c)
            cv2.circle(out, (int(x), int(y)), int(r) + 2, (0, 255, 0), 2)
            rows.append({"x": int(x), "y": int(y), "area_px": round(area, 1)})
    return out, pd.DataFrame(rows)


# ---------- 4. Main area = input + results ----------
tab_count, tab_help = st.tabs(["Count", "How it works"])

with tab_count:
    uploaded = st.file_uploader("Plate image", type=["png", "jpg", "jpeg", "tif"])

    if uploaded is None:
        st.info("Upload an image to get started.")
    else:
        data = np.frombuffer(uploaded.read(), np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)

        with st.spinner("Counting colonies..."):
            annotated, df = count_colonies(img, blur, min_area, max_area, invert, plate_mask)

        m1, m2 = st.columns(2)
        m1.metric("Colonies", len(df))
        m2.metric("Mean area (px)", f"{df['area_px'].mean():.0f}" if len(df) else "–")

        left, right = st.columns(2)
        left.image(img, channels="BGR", caption="Original", use_container_width=True)
        right.image(annotated, channels="BGR", caption="Detected", use_container_width=True)

        with st.expander("Colony table"):
            st.dataframe(df, use_container_width=True)
        st.download_button("Download CSV", df.to_csv(index=False), "colonies.csv", "text/csv")

with tab_help:
    st.markdown(
        """
        1. Image is converted to grayscale and blurred.
        2. Otsu thresholding separates colonies from agar.
        3. Connected blobs are filtered by area and circled.

        Tweak the sidebar settings if colonies are missed or merged.
        """
    )
