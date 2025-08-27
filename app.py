import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
import joblib

st.set_page_config(page_title="MNIST Digit Recognizer", layout="centered")
st.title("MNIST Digit Recognizer")

MODEL_FILE = "mnist_model.pkl"
try:
    model = joblib.load(MODEL_FILE)
    st.success("Loaded saved model")
except:
    st.error("Could not load the model. Make sure mnist_model.pkl exists.")
    st.stop()

uploaded_file = st.file_uploader("Upload a digit image (png/jpg)", type=["png","jpg","jpeg"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Uploaded Image", use_column_width=True)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    resized = cv2.resize(thresh, (28, 28))
    flattened = resized.flatten() / 255.0

    predicted_digit = model.predict([flattened])[0]
    st.success(f"Predicted Digit: {predicted_digit}")
    
    st.subheader("Preprocessed Image (28x28)")
    plt.imshow(resized, cmap="gray")
    plt.axis("off")
    st.pyplot(plt)
    