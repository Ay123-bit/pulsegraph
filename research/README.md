# Optional research track

The default app remains standard-library-only. Install the optional packages only when using these experiments:

```powershell
python -m pip install -r requirements-research.txt
```

## Real transaction data and model trade-offs

Get the public ULB/Worldline `creditcard.csv` from [Kaggle's dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) or the [UCI repository record](https://archive.ics.uci.edu/dataset/492/credit+card+fraud+detection), then put it at `data/creditcard.csv`. Do not commit the CSV. Run:

```powershell
python research/real_data_benchmark.py --csv data/creditcard.csv
```

This trains a class-weighted scikit-learn logistic regression and a two-layer PyTorch MLP, with train-only scaling, chronological 60/20/20 partitions, validation-only threshold choice, PR-AUC/ROC-AUC/precision/recall/F1, and basic fit/inference timing. The resulting JSON is local and ignored by Git. UCI lists CC BY 4.0; retain attribution and check the selected download's own terms.

## NLP and Hugging Face fine-tuning

Run:

```powershell
python research/finetune_financial_nlp.py --epochs 3
```

This fine-tunes DistilBERT with Hugging Face Transformers on the `sentences_allagree` configuration of Financial PhraseBank, then saves a model and accuracy/macro-F1 metrics locally. It is a genuine NLP/deep-learning fine-tuning exercise, but the task is financial sentence sentiment, not fraud classification or transaction narrative understanding. Financial PhraseBank carries CC BY-NC-SA 3.0 terms; check licensing before redistributing fine-tuned weights or outputs.

## Paper reproduction and multi-agent workflow

See [PAPER_REPRODUCTION.md](PAPER_REPRODUCTION.md) for the bounded reproduction plan and its deviations. `python app.py multi-agent --question "..."` runs three explicitly separated Gemini passes: investigator (tool calling), evidence reviewer (checks the returned packet against cited/tool evidence), and safety reviewer (checks scope and action claims). The JSON includes each role's answer and latency/token totals. It is a prototype workflow; role separation is not an independent guarantee of truth.
