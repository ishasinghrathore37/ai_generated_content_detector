import torch
import matplotlib.pyplot as plt
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import roc_curve, auc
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

probs = []

with torch.no_grad():
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        outputs = model(**inputs)
        prob = torch.softmax(outputs.logits, dim=1)[0][1].item()
        probs.append(prob)
        
fpr, tpr, _ = roc_curve(labels, probs)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - AI Text Detection")
plt.legend()
plt.show()


human_scores = [p for p, l in zip(probs, labels) if l == 0]
ai_scores = [p for p, l in zip(probs, labels) if l == 1]

plt.figure()
plt.hist(human_scores, bins=20, alpha=0.6, label="Human")
plt.hist(ai_scores, bins=20, alpha=0.6, label="AI")
plt.xlabel("AI Probability Score")
plt.ylabel("Frequency")
plt.title("Score Distribution")
plt.legend()
plt.show()