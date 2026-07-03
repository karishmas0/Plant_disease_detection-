import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "plant_disease_finetune" / "plant_disease_resnet18_best.pt"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


@st.cache_resource
def load_model():
    class_names = json.loads(CLASS_NAMES_PATH.read_text())

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

    return model, class_names


def predict(image: Image.Image, model, class_names):
    x = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    top5_prob, top5_idx = torch.topk(probs, 5)
    return [
        (class_names[idx].replace("___", " - ").replace("_", " "), prob.item())
        for idx, prob in zip(top5_idx.tolist(), top5_prob.tolist())
    ]


st.set_page_config(page_title="Plant Disease Classifier", page_icon="🌿")
st.title("🌿 Plant Disease Classifier")
st.write("Upload a leaf image to identify the plant and detect possible disease.")

model, class_names = load_model()

uploaded_file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded image", use_container_width=True)

    with st.spinner("Analyzing..."):
        results = predict(image, model, class_names)

    label, confidence = results[0]
    st.success(f"**Prediction:** {label} ({confidence * 100:.2f}% confidence)")

    st.subheader("Top 5 predictions")
    for label, confidence in results:
        st.write(f"{label}: {confidence * 100:.2f}%")
        st.progress(confidence)
