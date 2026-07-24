import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

st.set_page_config(page_title="한국 양식 어종 자동 식별기", page_icon="🐟")

KOR = {
    "Olive flounder": "넙치",
    "Korea rockfish": "조피볼락",
    "Red seabream": "참돔",
    "Black porgy": "감성돔",
    "Rock bream": "돌돔",
}

MODEL_PATH = "fish_classifier_5species.pth"


@st.cache_resource
def load_model():
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    labels = ckpt["labels"]
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(labels))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, labels


tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def predict(model, labels, img):
    x = tf(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0]
    pairs = sorted(zip(labels, probs.tolist()), key=lambda t: t[1], reverse=True)
    return pairs


# ---------- UI ----------
st.title("🐟 한국 양식 어종 자동 식별기")
st.caption(
    "넙치 · 조피볼락 · 참돔 · 감성돔 · 돌돔 5종을 분류합니다. "
    "AI Hub 어류 데이터로 학습한 EfficientNet 전이학습 모델입니다."
)

model, labels = load_model()

uploaded = st.file_uploader("어류 사진을 올려주세요", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("사진을 업로드하면 어종을 분석합니다.")
else:
    img = Image.open(uploaded)
    col1, col2 = st.columns(2)

    with col1:
        st.image(img, caption="입력 이미지", use_container_width=True)

    with col2:
        with st.spinner("분석 중..."):
            pairs = predict(model, labels, img)

        top_name, top_prob = pairs[0]
        st.subheader("분석 결과")
        st.metric("예측 어종", f"{KOR.get(top_name, top_name)}", f"신뢰도 {top_prob:.1%}")

        st.write("**전체 확률**")
        for name, p in pairs:
            st.write(f"{KOR.get(name, name)} ({name})")
            st.progress(min(max(p, 0.0), 1.0))

    st.divider()
    st.caption(
        "※ 본 모델은 양식장 수조 환경에서 촬영된 데이터로 학습되었으며, "
        "학습에 사용된 5종 이외의 어종은 분류할 수 없습니다."
    )
