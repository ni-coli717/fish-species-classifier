import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

st.set_page_config(page_title="한국 양식 어종 자동 식별기", page_icon="🐟")

MODEL_PATH = "species_classifier_v1.pth"

# 모델 구조 후보 (저장된 가중치에 맞는 것을 자동으로 찾음)
CANDIDATES = ["efficientnet_b0", "mobilenet_v2", "efficientnet_b1", "resnet18", "resnet34"]


def build(arch: str, n_classes: int):
    m = getattr(models, arch)(weights=None)
    if hasattr(m, "classifier") and isinstance(m.classifier, nn.Sequential):
        idx = len(m.classifier) - 1
        m.classifier[idx] = nn.Linear(m.classifier[idx].in_features, n_classes)
    elif hasattr(m, "fc"):
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


@st.cache_resource
def load_model():
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    labels = ckpt["labels"]
    state = ckpt["state_dict"]

    for arch in CANDIDATES:
        try:
            m = build(arch, len(labels))
            m.load_state_dict(state)
            m.eval()
            return m, labels, arch
        except Exception:
            continue
    raise RuntimeError("저장된 가중치에 맞는 모델 구조를 찾지 못했습니다.")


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
    return sorted(zip(labels, probs.tolist()), key=lambda t: t[1], reverse=True)


# ---------- UI ----------
st.title("🐟 한국 양식 어종 자동 식별기")
st.caption("참돔 · 감성돔 · 돌돔 · 넙치 · 조피볼락 5종을 분류합니다.")

try:
    model, labels, arch = load_model()
except Exception as e:
    st.error(f"모델을 불러오지 못했습니다: {e}")
    st.stop()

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
        st.metric("예측 어종", top_name, f"신뢰도 {top_prob:.1%}")

        st.write("**전체 확률**")
        for name, p in pairs:
            st.write(f"{name} — {p:.1%}")
            st.progress(min(max(p, 0.0), 1.0))

st.divider()
st.caption(
    f"모델: {arch} (전이학습) · 프로토타입 단계 — 학습 데이터가 적어 정확도가 낮을 수 있습니다. "
    "학습에 사용된 5종 이외의 어종은 분류할 수 없습니다."
)
