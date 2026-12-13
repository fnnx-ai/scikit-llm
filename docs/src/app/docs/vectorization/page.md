---
title: Vectorization
---

`Vectorizer` turns texts into embedding vectors with a provider's embedding model. The result is a numeric matrix that any scikit-learn estimator can use, for example a classifier, a clustering model or a nearest-neighbor index.

```python
from skllm import Vectorizer
from skllm.datasets import get_classification_dataset

X, y = get_classification_dataset()

vectors = Vectorizer().fit_transform(X)
vectors.shape   # (30, d): one row per text, d set by the embedding model
```

The default model is `openai::text-embedding-3-small`. You can use any provider that offers embeddings, for example `Vectorizer(model="google::gemini-embedding-001")`. Anthropic has no embedding models, so the first request raises `BackendError`. See [Models and providers](/docs/models-and-providers).

The vectorizer learns nothing from data. You can call `transform` without calling `fit` first. Calling `fit` only checks the parameters and sends no request.

## Batches and options

Texts are sent in batches. `batch_size` sets how many texts go in one request and defaults to 32. `max_concurrency` limits how many batch requests run at the same time. Rows always come back in input order.

Other options for the embedding endpoint go in `model_params` and are passed on unchanged. For example, `Vectorizer(model_params={"dimensions": 256})` asks OpenAI for shorter vectors.

## Output and failures

`transform` returns a float64 numpy array with one row per text. The width is set by the embedding model. An empty input returns an array of shape `(0, 0)` and sends no request.

A failed request stops the whole call, even with the default `on_error="fill"`. You get the provider's error, and `errors_` stays empty because no row was filled.

```python
vectorizer = Vectorizer()
vectorizer.transform(X)     # raises the provider's error if a request fails
vectorizer.errors_          # ()
```

Other estimators fill a failed sample with a value that means "no answer", such as `""` or `None`. An embedding has no such value. A zero vector would look like a real row to the next estimator, which would then train on it without any error. `usage_` still counts the requests that finished before the failure. See [Batch execution and error handling](/docs/batch-execution-and-error-handling).

## Embeddings in a pipeline

Put the vectorizer in front of a standard scikit-learn estimator:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from skllm import Vectorizer
from skllm.datasets import get_classification_dataset

X, y = get_classification_dataset()

pipeline = Pipeline(
    [
        ("embed", Vectorizer(batch_size=32)),
        ("classify", LogisticRegression()),
    ]
)
pipeline.fit(X, y)
pipeline.predict(["The plot dragged, but the soundtrack was worth it."])
```

The logistic regression makes the predictions and sends no requests. The vectorizer sends requests on every `fit` and every `predict`. A grid search or cross-validation over this pipeline embeds the same texts again for each fit. To avoid that, embed once with `Vectorizer().transform(X)` and tune the next estimator on the matrix.

[Dynamic few-shot classification](/docs/dynamic-few-shot-classification) and [Cluster labeling](/docs/cluster-labeling) also use a vectorizer internally.
