"""Embed text with a Hugging Face encoder and rank it by cosine similarity."""

import torch
import torch.nn.functional as functional
from transformers import AutoModel, AutoTokenizer


def mean_pool(
    token_embeddings: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    summed = torch.sum(token_embeddings * mask, dim=1)
    return summed / torch.clamp(mask.sum(dim=1), min=1e-9)


def main() -> None:
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    texts = [
        "A guide to machine learning model evaluation.",
        "How to prepare vegetables for dinner.",
        "ROC-AUC measures binary classification ranking quality.",
    ]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    encoded = tokenizer(
        texts, padding=True, truncation=True, return_tensors="pt"
    )
    with torch.inference_mode():
        embeddings = mean_pool(
            model(**encoded).last_hidden_state, encoded["attention_mask"]
        )
        embeddings = functional.normalize(embeddings, p=2, dim=1)
        scores = embeddings @ embeddings[0]

    for index in torch.argsort(scores, descending=True).tolist():
        print(f"{scores[index].item():.3f}  {texts[index]}")


if __name__ == "__main__":
    main()
