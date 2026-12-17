# Tabular AutoML

::: app.tabular_automl.services

::: app.tabular_automl.orchestrator

::: app.tabular_automl.router

The AutoGluon training wrapper (`AutoGluonTrainer`) and the tabular task
models live in the consolidated ML engine: `app.ml_engine.trainer` and
`app.ml_engine.model` (see the [ML engine reference](ml_engine.md)).

## Multi-label training (`task_type=tabular_multilabel`)

`POST /automl/tabular/best_model/` also trains multi-label models: pass all
target columns as one comma-separated string in `target_column_name`
(whitespace around entries is stripped; duplicates are dropped) together
with `task_type=tabular_multilabel`. At least two target columns are
required, and a comma-separated list is rejected for every other task type.

AutoGluon 1.x has no native multilabel problem type, so the engine trains
one standard `TabularPredictor` per target column — the other label
columns are dropped from each per-label fit so no label leaks in as a
feature. The caller's time budget is split evenly across labels.

What you get back:

- **Leaderboard**: one AutoGluon board per label, concatenated with a
  leading `label` column.
- **Test metrics**: per-label suites keyed `<label>:<metric>`, plus
  `hamming_accuracy`, `exact_match_accuracy`, `micro_f1` and `macro_f1`
  over the binary labels; `train_acc` is the per-label mean.
- **Model zip**: one predictor directory per label (`labels/label_<i>`,
  each a plain `TabularPredictor.load(dir)`-able AutoGluon model), a
  `multilabel_metadata.json` mapping labels to directories, and a
  `tabular_deployment_instructions.md` that leads with the per-label
  loading recipe. The AutoDW upload's `deployment_instructions` field
  carries the same multi-label-first instructions.

See [loading and deploying models](../loading_model.md) for the full
loading recipe, and [`MultilabelTabularPredictor`](ml_engine.md) for the
runtime wrapper the engine uses during training.
