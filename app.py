import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from transformers import BertTokenizer, BertModel


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


image_model = models.resnet18(pretrained=False)
image_model.fc = nn.Linear(image_model.fc.in_features, 2)
image_model.load_state_dict(torch.load("models/image_model.pth", map_location=device))
image_model.to(device)
image_model.eval()

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


class TextClassifier(nn.Module):
    def __init__(self):
        super(TextClassifier, self).__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        self.classifier = nn.Linear(768, 2)   # MUST be classifier (not fc)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        return self.classifier(pooled_output)

text_model = TextClassifier()
text_model.load_state_dict(
    torch.load("models/text_model/bert_text_detector.pt", map_location=device)
)
text_model.to(device)
text_model.eval()

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")


st.title("🧠 AI Content Detector (Image + Text)")

st.markdown("---")


st.subheader("📷 Image Detection")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

image_prediction = None

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image)

    image_tensor = image_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = image_model(image_tensor)
        probs = F.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)

    image_classes = ["AI Generated Image", "Real Image"]
    image_prediction = image_classes[pred.item()]

    st.write("Prediction:", image_prediction)
    st.write("Confidence:", round(conf.item() * 100, 2), "%")

st.markdown("---")


st.subheader("📝 Text Detection")

text_input = st.text_area("Enter Text to Analyze")

text_prediction = None

if text_input:
    encoding = tokenizer(
        text_input,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        output = text_model(input_ids, attention_mask)
        probs = F.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)

    text_classes = ["AI Generated Text", "Human Written Text"]
    text_prediction = text_classes[pred.item()]

    st.write("Prediction:", text_prediction)
    st.write("Confidence:", round(conf.item() * 100, 2), "%")

st.markdown("---")


if image_prediction and text_prediction:
    st.subheader("🎯 Final Verdict")

    if "AI" in image_prediction or "AI" in text_prediction:
        st.error("⚠️ This content is likely AI Generated")
    else:
        st.success("✅ This content appears Human Generated")