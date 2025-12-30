import streamlit as st
st.write("APP LOADED ✅")
st.write("If you see this, Streamlit can render.")
import numpy as np
import cv2
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="手寫數字辨識")
if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)

@st.cache_resource
def load_model():
    model = CNN()
    model.load_state_dict(torch.load("model.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

st.title("手寫數字辨識（PyTorch）")

canvas = st_canvas(
    stroke_width=12,
    stroke_color="white",
    background_color="black",
    width=280,
    height=280,
    drawing_mode="freedraw",
    key=f"canvas_{st.session_state.canvas_key}",
)

if st.button("🧹 清除畫布"):
    st.session_state.canvas_key += 1
    st.rerun()


def preprocess(img_rgba):
    gray = cv2.cvtColor(img_rgba, cv2.COLOR_RGBA2GRAY)
    _, bw = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    kernel = np.ones((2, 2), np.uint8)
    bw = cv2.erode(bw, kernel, iterations=1)

    coords = cv2.findNonZero(bw)
    if coords is None:
        return None

    x, y, w, h = cv2.boundingRect(coords)
    cropped = bw[y:y+h, x:x+w]

    # 補成正方形並置中
    size = max(w, h)
    padded = np.zeros((size, size), dtype=np.uint8)
    y0 = (size - h) // 2
    x0 = (size - w) // 2
    padded[y0:y0+h, x0:x0+w] = cropped

    # MNIST 風格：20x20 中心 + 留邊
    resized = cv2.resize(padded, (20, 20), interpolation=cv2.INTER_AREA)
    canvas28 = np.zeros((28, 28), dtype=np.uint8)
    canvas28[4:24, 4:24] = resized

    x = canvas28.astype("float32") / 255.0
    x = torch.tensor(x).unsqueeze(0).unsqueeze(0)
    return x


if canvas.image_data is not None:
    img = canvas.image_data

    # 判斷是否真的有畫東西（不是全黑）
    gray = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    ink = np.count_nonzero(gray > 10)

    if ink < 30:
        st.info("請在畫布上寫一個數字 ✍️")
    else:
        x = preprocess(img)

        if x is None:
            st.info("筆畫太細或太長，請寫粗一點、短一點，並寫在中間 ✍️")
        else:
            with torch.no_grad():
                logits = model(x)
                probs = torch.softmax(logits, dim=1).numpy()[0]

            pred = int(np.argmax(probs))
            st.markdown(f"## 預測結果：{pred}")

            fig = plt.figure()
            plt.bar(range(10), probs)
            plt.xticks(range(10))
            plt.ylim(0, 1)
            st.pyplot(fig)

