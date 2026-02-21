import torch
from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts, truncation=True, padding=True, max_length=256
        )
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


def load_data():
    with open("data/text/human.txt", encoding="utf-8") as f:
        human = f.readlines()
    with open("data/text/ai.txt", encoding="utf-8") as f:
        ai = f.readlines()

    texts = human + ai
    labels = [0] * len(human) + [1] * len(ai)
    return texts, labels


tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
texts, labels = load_data()

dataset = TextDataset(texts, labels, tokenizer)
loader = DataLoader(dataset, batch_size=8, shuffle=True)

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased", num_labels=2
)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

model.train()
for epoch in range(2):
    for batch in loader:
        optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} completed")

torch.save(model.state_dict(), "models/text_model/bert_text_detector.pt")
print("Model saved successfully")