"""Fine-tune a Hugging Face DistilBERT classifier on Financial PhraseBank.

This demonstrates financial NLP transfer learning, not fraud classification.
The dataset is small and licensed CC BY-NC-SA 3.0; check its terms before reuse.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
# Force the intended PyTorch backend even when TensorFlow/Keras is installed globally.
os.environ.setdefault("USE_TF", "0")
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--output-dir", default="research/financial_nlp_model")
    args = parser.parse_args()
    dataset = load_dataset("takala/financial_phrasebank", "sentences_allagree",
                           trust_remote_code=True)["train"].train_test_split(
        test_size=.2, seed=17, stratify_by_column="label")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    def tokenize(batch):
        return tokenizer(batch["sentence"], truncation=True, max_length=128)
    encoded = dataset.map(tokenize, batched=True).remove_columns(["sentence"])
    encoded = encoded.rename_column("label", "labels")
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=3)
    def metrics(eval_pred):
        logits, labels = eval_pred
        pred = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, pred), "macro_f1": f1_score(labels, pred, average="macro")}
    training = TrainingArguments(output_dir=args.output_dir, num_train_epochs=args.epochs,
        learning_rate=2e-5, per_device_train_batch_size=16, per_device_eval_batch_size=32,
        weight_decay=.01, eval_strategy="epoch", save_strategy="no", report_to="none",
        seed=17, data_seed=17, fp16=torch.cuda.is_available())
    trainer = Trainer(model=model, args=training, train_dataset=encoded["train"],
                      eval_dataset=encoded["test"], processing_class=tokenizer, compute_metrics=metrics)
    started = time.perf_counter(); trainer.train(); fit_s = time.perf_counter() - started
    started = time.perf_counter(); evaluation = trainer.evaluate(); eval_s = time.perf_counter() - started
    trainer.save_model(args.output_dir); tokenizer.save_pretrained(args.output_dir)
    result = {"dataset": "Financial PhraseBank sentences_allagree", "task": "three-class financial sentence sentiment",
              "base_model": args.model, "seed": 17, "epochs": args.epochs,
              "metrics": {k: float(v) for k, v in evaluation.items() if k.startswith("eval_")},
              "train_seconds": round(fit_s, 2), "evaluation_seconds": round(eval_s, 2),
              "caveat": "This is a small sentiment dataset, not transaction descriptions or fraud labels."}
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
