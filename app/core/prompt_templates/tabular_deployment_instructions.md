# Loading and/or Deploying a trained model

- Once the AutoML tool is done, it will point you to a folder with the results/or you can find the results.zip from AutoDW

{% if multilabel %}
## Multi-label model - Loading (task type `tabular_multilabel`)

This model was trained with **one standard AutoGluon predictor per target
column** — there is no single combined predictor to load. Inside the
extracted folder:

- the sub-predictors live in `labels/label_0`, `labels/label_1`, ...
  (directories ending in `-clone-opt` are the deployment-optimized clones)
- `multilabel_metadata.json` maps each target column to its directory:

```
import json
from autogluon.tabular import TabularPredictor

with open("multilabel_metadata.json") as f:
    metadata = json.load(f)

predictors = {
    label: TabularPredictor.load(directory)
    for label, directory in metadata["predictor_dirs"].items()
}
for label, predictor in predictors.items():
    print(label, predictor.predict(test_data))
```

- Each sub-predictor expects the feature columns it was trained with — the
  other target columns are not features and must not be required for
  prediction
- `predictor.pkl` in the zip root is the training engine's runtime handle;
  unpickling it needs the ALFIE AutoML engine code, so deploy the per-label
  directories instead
{% else %}
## Tabular model - Loading

- Once you have this folder (extract the zip if it is one), you can simply do

```
from autogluon.tabular import TabularPredictor
predictor = TabularPredictor.load(predictor_path)
```

- Now to predict something you can do, `predictor.predict(test_data)` or `predictor.predict(test_data, model = 'X')` for a specific model
- For more instructions on how to use this, please refer to the [AutoGluon documentation page](https://auto.gluon.ai/stable/tutorials/tabular/tabular-essentials.html#loading-a-trained-predictor)

## Multi-label models (task type `tabular_multilabel`)

- Multi-label fits train one standard AutoGluon predictor per target column —
  there is no single combined predictor to load. The sub-predictors live in
  `labels/label_0`, `labels/label_1`, ... inside the extracted folder
  (directories ending in `-clone-opt` are the deployment-optimized clones).
- `multilabel_metadata.json` in the same folder maps each target column to its
  directory:

```
import json
from autogluon.tabular import TabularPredictor

with open("multilabel_metadata.json") as f:
    metadata = json.load(f)

predictors = {
    label: TabularPredictor.load(directory)
    for label, directory in metadata["predictor_dirs"].items()
}
for label, predictor in predictors.items():
    print(label, predictor.predict(test_data))
```

- Each sub-predictor expects the feature columns it was trained with — the
  other target columns are not features and must not be required for
  prediction.
{% endif %}

## Tabular model - Deployment
{% if multilabel %}
- The deployment considerations below apply to each per-label sub-predictor.
{% endif %}

## Deployment Considerations

When deploying an AutoGluon Tabular model to production, the saved predictor directory should be treated as an **immutable artifact**. The predictor already includes all preprocessing, feature transformations, and ensemble logic, so no separate pipeline code is required.

### Recommended Deployment Pattern

- Package the extracted predictor directory together with:
  - Your inference service code (e.g. FastAPI, Flask)
  - A pinned Python environment (e.g. `requirements.txt` or Docker image)

- Load the predictor **once at service startup**, not per request
- Reuse the in-memory predictor object for all inference calls

Example (FastAPI-style initialization):

```python
from autogluon.tabular import TabularPredictor

predictor = TabularPredictor.load("/models/automl_predictor")
```

### Input Validation

At inference time:

- Inputs must be provided as a pandas DataFrame
- Feature columns must exactly match those used during training
- The target column must **not** be included

It is strongly recommended to:

- Validate column names and data types before prediction
- Reject or log requests with missing or extra columns

### Performance and Scaling

- AutoGluon predictors are CPU-optimized by default
- For high-throughput use cases:
  - Run multiple workers (e.g. `uvicorn --workers N`)
  - Consider batching predictions where possible

- For low-latency scenarios, avoid model reloading and disk access during requests

### Model Versioning and Updates

- Each trained predictor directory should be versioned (e.g. by dataset ID, timestamp, or hash)
- Deployments should reference models by versioned paths
- Rolling updates can be achieved by loading a new predictor and switching traffic

### Serialization and Portability

- The predictor directory is **not** framework-agnostic; it must be used with AutoGluon
- Python and AutoGluon versions should match (or be compatible) between training and deployment environments
- Containerized deployment (Docker) is recommended for reproducibility
