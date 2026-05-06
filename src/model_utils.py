import torch
import torch.nn.functional as F

def predict_with_confidence(model, tokenizer, text):
    encoding = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**encoding)

    probs = F.softmax(outputs.logits, dim=1)
    pred = torch.argmax(probs).item()
    confidence = probs[0][pred].item()

    return pred, round(confidence * 100, 2)