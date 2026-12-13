---
title: Saving and loading
---

`save` writes a fitted estimator to an FNNX bundle. A bundle is one file. It holds the fitted estimator, a description of its input and output, the names of the API keys it needs at run time, and the package versions it depends on. The keys themselves are never saved. You can load the same file back into Python or [serve it](/docs/serving-bundles) with the FNNX runtime.

{% callout title="What is FNNX?" %}
[FNNX](https://fnnx.ai) is an open format for packaging and deploying machine learning models. A bundle carries everything needed to run the model, and the FNNX runtime runs it. The `fnnx` package is installed with scikit-llm. See the [FNNX repository](https://github.com/fnnx-ai/FNNX) for the format and the runtime.
{% /callout %}

```python
import skllm
from skllm import ZeroShotClassifier
from skllm.datasets import get_classification_dataset

X, y = get_classification_dataset()
clf = ZeroShotClassifier().fit(None, y)

clf.save("model.fnnx")  # same as skllm.save(clf, "model.fnnx")
```

## What you can save

You can save any fitted scikit-learn object that contains at least one scikit-llm estimator. This includes a single estimator, a `Pipeline` that mixes scikit-llm and scikit-learn steps, and a [consensus classifier](/docs/consensus-classification). The whole object goes into the bundle as it is.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from skllm import Vectorizer

pipeline = Pipeline(
    [
        ("embed", Vectorizer()),
        ("classify", LogisticRegression()),
    ]
).fit(X, y)

skllm.save(pipeline, "pipeline.fnnx")
```

Saving an unfitted estimator raises `NotFittedError`. Estimators that learn nothing from data, such as the summarizer, the translator, the rubric scorer and the vectorizer, count as fitted, so you can save them right after you create them. An object with no scikit-llm estimator in it raises `ValueError`.

## What the bundle contains

The bundle keeps the full fitted state: the label set, few-shot examples, cluster names and so on. It also keeps the settings you gave the estimator, such as the model name, the prompt, `model_params`, `alias`, `on_error` and `max_concurrency`. These are fixed at save time. A call to a saved bundle can change the credentials and the generation parameters, but nothing else. To change the model, the prompt or the labels, save a new bundle.

The bundle also lists the package to install, `scikit-llm` at the exact version that wrote it, with the extras its providers need.

An extractor built from a pydantic model is saved with the plain JSON Schema of that model. Loading it does not need your class or pydantic.

## What the bundle never contains

API keys and base URLs are never written to a bundle, or to any pickle of a scikit-llm estimator. A restored estimator has no key:

```python
clf = ZeroShotClassifier(api_key="sk-secret").fit(None, y)
clf.save("model.fnnx")

restored = skllm.load("model.fnnx").unwrap()
restored.api_key  # None
```

Instead, the bundle records which keys it needs. Each provider used without an alias needs a `<provider>_api_key`, such as `openai_api_key`. Each alias needs a `credential_<alias>`. Providers without keys, such as Ollama, need nothing. A fitted cluster labeler needs no key either, because it only looks up names that it already has. [Serving bundles](/docs/serving-bundles) shows how to pass these keys.

{% callout type="warning" title="A bundle can still hold sensitive data" %}
A bundle holds no keys, but it can hold training data. A few-shot classifier keeps every example it was fitted on. A dynamic few-shot classifier also keeps their embeddings.
{% /callout %}

## Load a bundle

`skllm.load` returns a loaded model that runs through the FNNX runtime, the same way a served copy runs. It has one method, the one the estimator used: `predict` for a classifier or scorer, and `transform` for a transformer. It takes and returns the same types as the original estimator.

```python
model = skllm.load("model.fnnx")

model.predict(["Absolutely worth the price."])
```

Calling the other method raises an error that names the right one:

```python
model.transform(["Absolutely worth the price."])
# AttributeError: This bundle answers through 'predict', not 'transform'.
```

The loaded model has nothing else, such as `predict_proba`, `errors_` or `usage_`. To get the full estimator back, call `unwrap()`. You can then inspect it, refit it or put it into a new pipeline.

```python
estimator = model.unwrap()

estimator.predict_proba(["Absolutely worth the price."])
estimator.usage_.total
```

If a newer scikit-llm wrote the estimator state in a format your version cannot read, you get a `ValueError` that asks you to upgrade.

## Credentials for a loaded bundle

A loaded model finds its keys the same way a live estimator does, through the [configuration](/docs/credentials-and-configuration) of your process. It looks them up again on every call, so the same model works inside any `config_context`:

```python
with skllm.config_context(openai_api_key="sk-..."):
    model.predict(["Absolutely worth the price."])
```

An `OPENAI_API_KEY` environment variable works too, and so does `config_context(credentials={"team_a": "sk-..."})` for a bundle with aliased estimators. The model passes on only the keys the bundle needs and ignores the rest.

## Run a bundle in its own environment

By default the bundle runs in your current process. This needs a scikit-llm version that can read the bundle. To avoid this, use `StdIOHandler`. It runs the bundle in a separate environment built from the versions the bundle lists:

```python
from fnnx.handlers.stdio import StdIOHandler

model = skllm.load("model.fnnx", handler=StdIOHandler)
```

Credentials work the same way with either handler.

{% callout type="warning" title="Load only bundles you trust" %}
Loading, unwrapping or running a bundle runs the code inside it.
{% /callout %}
