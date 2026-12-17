import streamlit as st
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load checkpoint
checkpoint = torch.load(
    "efficientnet_b0.pth",
    map_location=device,
    weights_only=True
)

class_names = checkpoint["class_names"]

# Load EfficientNet-B0 architecture
model = models.efficientnet_b0(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(class_names)
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

# Preprocessing (same as pretrained EfficientNet-B0)
weights = models.EfficientNet_B0_Weights.DEFAULT
transform = weights.transforms()

# Streamlit interface
st.title("Solar Panel Defect Classification")

st.write("Upload an image of a solar panel to identify its condition.")

uploaded_file = st.file_uploader(
    "Upload Solar Panel Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict"):

        image_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image_tensor)

            probabilities = torch.softmax(output, dim=1)

            confidence, predicted = torch.max(probabilities, dim=1)

        predicted_class = class_names[predicted.item()]
        confidence_score = confidence.item() * 100

        st.success(f"Prediction: {predicted_class}")

        st.metric("Confidence", f"{confidence_score:.2f}%")