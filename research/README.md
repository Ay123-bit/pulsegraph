# Optional research track

The default app remains standard-library-only. Install the optional packages only when using these experiments:

```powershell
python -m pip install -r requirements-research.txt
```

## Real transaction data and model trade-offs

Get the public ULB/Worldline `creditcard.csv` from [Kaggle's dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) or [OpenML dataset 1597](https://www.openml.org/search?id=1597&type=data), then put it at `data/creditcard.csv`. The same CSV is mirrored by the [TensorFlow imbalanced-data tutorial](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv). Do not commit the CSV. Run:

```powershell
python research/real_data_benchmark.py --csv data/creditcard.csv
```

This trains a class-weighted scikit-learn logistic regression and a two-layer PyTorch MLP, with train-only scaling, chronological 60/20/20 partitions, validation-only threshold choice, PR-AUC/ROC-AUC/precision/recall/F1, and basic fit/inference timing. The resulting JSON is local and ignored by Git. Attribute the ULB/Worldline collection and check the chosen host's terms; the Kaggle listing and mirrors can have different redistribution terms.

If you have a data-use-approved group column in a local CSV, pass `--group-column COLUMN_NAME`. The script excludes that column from model features and reports test-split precision, recall, false-positive rate, predicted-positive rate, and support by group. The public ULB file has no demographic fields, so this does not produce a fairness audit by itself. Do not upload protected or customer data or the generated group report to the public repository.

For an executable public fairness-methods exercise, download the [UCI Statlog German Credit dataset](https://archive.ics.uci.edu/dataset/144/statloggermancreditdata), extract its ZIP, then run:

```powershell
Invoke-WebRequest -Uri 'https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip' -OutFile 'data/german-credit.zip'
Expand-Archive -LiteralPath 'data/german-credit.zip' -DestinationPath 'data/german-credit/archive' -Force
python research/german_credit_fairness_audit.py
```

The script removes the combined personal-status/sex field from model inputs, uses it to form coarse evaluation groups, and reports selection, true-positive, and false-positive rates with Wilson 95% intervals. It uses five-repeat, stratified five-fold cross-validation and records per-repeat variation. This old 1,000-row German credit sample is a methods exercise, not a current-population or PayPal fairness audit; other fields can still proxy group membership. Raw data and JSON output stay local and ignored by Git.

## NLP and Hugging Face fine-tuning

Run:

```powershell
python research/finetune_financial_nlp.py --epochs 3
```

This fine-tunes DistilBERT with Hugging Face Transformers on the `sentences_allagree` configuration of [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank), then saves a model and accuracy/macro-F1 metrics locally. It is a genuine NLP/deep-learning fine-tuning exercise, but the task is financial sentence sentiment, not fraud classification or transaction narrative understanding. The dataset card lists CC BY-NC-SA 3.0; check licensing before redistributing fine-tuned weights or outputs.

## Paper reproduction and multi-agent workflow

See [PAPER_REPRODUCTION.md](PAPER_REPRODUCTION.md) for the bounded reproduction plan and its deviations. `python app.py multi-agent --question "..."` runs three explicitly separated Gemini passes: investigator (tool calling), evidence reviewer (checks the returned packet against cited/tool evidence), and safety reviewer (checks scope and action claims). `python app.py multi-agent-evaluate` runs one fixed synthetic case through those roles and reports tool routing, grounding/safety heuristic results, latency, tokens, retries, and optional cost. Each command uses three sequential API requests, so provider usage can incur charges. It is a prototype workflow; role separation is not an independent guarantee of truth.

## Graph ML and GraphRAG-style evidence retrieval

`python research/graph_ml_synthetic.py` trains a small two-layer GraphSAGE-style model. Its nodes are generated transactions; directed edges connect only to prior events sharing an account/device/IP. This is an implementation demonstration because ULB anonymization removed those entity identifiers. The Gemini tool set also exposes `retrieve_graph_evidence` next to lexical RAG and SQL tools. We describe this as graph-augmented retrieval, not a full GraphRAG platform.

For a public real-world graph benchmark, download the three transaction CSVs (`txs_features.csv`, `txs_classes.csv`, `txs_edgelist.csv`) from the [Elliptic++ authors' repository](https://github.com/git-disl/EllipticPlusPlus/tree/main/Transactions%20Dataset) and place them in `data/elliptic/`. The dataset includes transaction nodes, directed money-flow edges, class annotations, and coarse time steps. Run `python research/elliptic_graph_benchmark.py`. It compares a local-feature logistic baseline with the same baseline augmented by mean incoming-neighbor features from same-or-earlier time buckets. Threshold selection uses validation time steps only; unknown labels are excluded. The result is a transductive offline feature experiment on public Bitcoin data, not PayPal data or strict real-time evaluation; the model is a transparent feature baseline rather than a GNN. Review the dataset's terms and cite the authors before reuse; keep all three CSVs local.

## Same-task model comparison and cost instrumentation

After fine-tuning and setting `GEMINI_API_KEY`, run `python research/compare_financial_nlp_models.py --samples 16`. This compares the local fine-tuned DistilBERT model with a Gemini model on identical held-out financial sentences. For model IDs and current per-million-token price rates, pass `--gemini-model`, `--input-usd-per-million`, and `--output-usd-per-million`. Agent quality/latency/token comparisons use `python app.py agent-compare --models MODEL_A MODEL_B --repeat 5`; this makes 20 calls per model. `python app.py agent-evaluate --repeat 5` makes 20 calls total. For `app.py agent-evaluate`, `agent-compare`, `ask`, or `multi-agent`, set optional `GEMINI_INPUT_USD_PER_MILLION` and `GEMINI_OUTPUT_USD_PER_MILLION`; results include an estimated dollar cost only when both current rates are provided. These calls can incur API charges.

The run snapshot is [EXECUTED_RESULTS.md](EXECUTED_RESULTS.md). It separates measured outputs from Gemini evaluations that require a key and from fairness/production questions that the available data cannot answer.
