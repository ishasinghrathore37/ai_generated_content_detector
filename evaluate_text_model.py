import torch
import os
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from train_text_proper import load_data

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased", num_labels=2
)

model.load_state_dict(
    torch.load("models/text_model/bert_text_detector.pt", map_location="cpu")
)
model.eval()


texts, labels = load_data()

preds = []
probs = []

with torch.no_grad():
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        outputs = model(**inputs)
        prob = torch.softmax(outputs.logits, dim=1)[0][1].item()
        prediction = 1 if prob > 0.5 else 0
        preds.append(prediction)
        probs.append(prob)


acc = accuracy_score(labels, preds)
roc = roc_auc_score(labels, probs)
cm = confusion_matrix(labels, preds)

print("Accuracy:", acc)
print("ROC-AUC:", roc)
print("Confusion Matrix:\n", cm)