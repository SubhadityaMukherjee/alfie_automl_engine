# Accepted format for tabular datasets

- The tabular auto ML engine accepts any kind of tabular data such as CSV/TSV etc.
- You may not give a link to the dataset or upload a zip file.
- Ensure that you also tell the agent what task you want to accomplish - classification/
  regression etc and what your target column is

- For multi-label prediction (several binary/tag target columns, e.g. topic
  tags), pass all target columns as ONE comma-separated string (for example
  `spam, urgent, promo`) and use the task type `tabular_multilabel`. One
  model is trained per label column within the shared time budget; reported
  metrics include per-label scores plus hamming and exact-match accuracy.
