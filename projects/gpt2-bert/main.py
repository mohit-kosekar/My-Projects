"""Train tiny GPT-2 and BERT architectures offline on controlled language tasks."""

import torch
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    BertConfig,
    BertForSequenceClassification,
)


def optimize(model, inputs, labels, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    model.train()
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = model(input_ids=inputs, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(round(loss.item(), 4))
    model.eval()
    return losses[0], losses[-1]


def run():
    torch.manual_seed(19)
    torch.set_num_threads(1)
    nouns = ["order", "parcel", "package", "delivery", "shipment"]
    adjectives = ["great", "excellent", "bad", "terrible"]
    vocab = ["[CLS]", "the", "is", "arrives", "today", "tomorrow"] + nouns + adjectives

    def encode(rows):
        return torch.tensor([[vocab.index(w) for w in row.split()] for row in rows])

    # Reserve the last noun for compositional generalization checks.
    gpt = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocab),
            n_layer=1,
            n_head=2,
            n_embd=32,
            n_positions=12,
            bos_token_id=0,
            eos_token_id=None,
        )
    )
    train = encode([f"the {n} arrives today" for n in nouns[:-1]])
    loss = optimize(gpt, train, train, 45)
    with torch.no_grad():
        ids = encode(["the shipment"])
        for _ in range(2):
            token = gpt(ids).logits[:, -1].argmax(1, keepdim=True)
            ids = torch.cat([ids, token], 1)
    bert = BertForSequenceClassification(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            max_position_embeddings=16,
            pad_token_id=None,
        )
    )
    examples = [f"[CLS] {n} is {a}" for n in nouns for a in adjectives]
    labels = torch.tensor([1, 1, 0, 0] * len(nouns))
    data = encode(examples)
    classification_loss = optimize(bert, data[:-4], labels[:-4], 70)
    with torch.no_grad():
        pred = bert(data[-4:]).logits.argmax(1)
    return {
        "gpt2_training_loss": loss,
        "continuation": " ".join(vocab[i] for i in ids[0].tolist()),
        "bert_training_loss": classification_loss,
        "correct_of_four": int((pred == labels[-4:]).sum()),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
