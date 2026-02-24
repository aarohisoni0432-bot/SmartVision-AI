import streamlit as st
import numpy as np
from PIL import Image
from ultralytics import YOLO
import tensorflow as tf
import pandas as pd

from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.layers import Lambda

# IMPORTANT
tf.keras.config.enable_unsafe_deserialization()

st.set_page_config(page_title="AI Vision Suite", layout="wide")

# ---------------- SIDEBAR ----------------
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Classification", "Detection", "Performance", "About"]
)

# ---------------- YOLO ----------------
@st.cache_resource
def load_yolo():
    return YOLO("best.pt")

yolo = load_yolo()

# ---------------- LOAD CNN MODELS ----------------
@st.cache_resource
def load_models():

    custom = {
        "preprocess_input": preprocess_input,
        "Lambda": Lambda
    }

    models = {}

    models["VGG16"] = tf.keras.models.load_model(
        "models/VGG16_final.keras",
        custom_objects=custom,
        compile=False,
        safe_mode=False
    )

    models["ResNet50"] = tf.keras.models.load_model(
        "models/ResNet50.keras",
        custom_objects=custom,
        compile=False,
        safe_mode=False
    )

    models["MobileNetV2"] = tf.keras.models.load_model(
        "models/MobileNetV2.keras",
        custom_objects=custom,
        compile=False,
        safe_mode=False
    )

    models["EfficientNetB0"] = tf.keras.models.load_model(
        "models/EfficientNetB0.keras",
        custom_objects=custom,
        compile=False,
        safe_mode=False
    )

    return models

models = load_models()

# ---------------- PREPROCESS ----------------
def preprocess(img):
    img = img.resize((224,224))
    arr = np.array(img)
    arr = np.expand_dims(arr,0)
    return preprocess_input(arr)

# ================= HOME =================
if page == "Home":
    st.title("AI Vision Suite")
    st.write("CNN Classification + YOLO Detection")

# ================= CLASSIFICATION =================
elif page == "Classification":

    st.header("Classification")

    file = st.file_uploader("Upload Image",type=["jpg","png","jpeg"])

    if file:
        img = Image.open(file)
        st.image(img,use_container_width=True)

        x = preprocess(img)

        rows = []

        for name, model in models.items():
            pred = model.predict(x,verbose=0)[0]
            conf = round(float(np.max(pred))*100,2)
            rows.append([name,conf])

        df = pd.DataFrame(rows,columns=["Model","Confidence %"])
        st.dataframe(df)
        st.bar_chart(df.set_index("Model"))

# ================= DETECTION =================
elif page == "Detection":

    st.header("YOLO Detection")

    conf = st.slider("Confidence",0.1,1.0,0.4)

    file = st.file_uploader("Upload Detection Image",type=["jpg","png"],key="det")

    if file:
        img = Image.open(file)
        res = yolo.predict(img,conf=conf)
        st.image(res[0].plot(),use_container_width=True)

# ================= PERFORMANCE =================
elif page == "Performance":

    acc = {"VGG16":78,"ResNet50":82,"MobileNetV2":74,"EfficientNetB0":85}
    speed = {"VGG16":120,"ResNet50":150,"MobileNetV2":80,"EfficientNetB0":110}

    st.bar_chart(acc)
    st.bar_chart(speed)

# ================= ABOUT =================
elif page == "About":

    st.write("""
Models:
• VGG16  
• ResNet50  
• MobileNetV2  
• EfficientNetB0  
• YOLOv8  

Stack:
TensorFlow + Streamlit + Ultralytics
""")