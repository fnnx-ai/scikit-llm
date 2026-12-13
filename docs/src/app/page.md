---
title: Quick start
---

Scikit-LLM turns language models into scikit-learn estimators. You classify, extract, score, tag and embed text with the usual `fit`, `predict` and `transform` calls.

## Installation

Scikit-LLM needs Python 3.10 or newer. The core package supports OpenAI, any OpenAI-compatible endpoint and a local Ollama server.

```bash
pip install scikit-llm
```

Other providers come as extras. A missing extra only affects its own provider.

| Command | Adds |
| --- | --- |
| `pip install scikit-llm[anthropic]` | Anthropic |
| `pip install scikit-llm[google]` | Google (Gemini API) |
| `pip install scikit-llm[litellm]` | LiteLLM (Azure, Bedrock, Vertex AI and others) |
| `pip install scikit-llm[typesafe]` | TypeSafe |
| `pip install scikit-llm[all]` | all of the above |

## A first prediction

Set your OpenAI key in the environment.

```bash
export OPENAI_API_KEY="sk-..."
```

Then fit a classifier and predict.

```python
from skllm import ZeroShotClassifier
from skllm.datasets import get_classification_dataset

X, y = get_classification_dataset()  # 30 short movie reviews

clf = ZeroShotClassifier()  # uses openai::gpt-5.6-sol
clf.fit(None, y)
labels = clf.predict(X)
```

A zero-shot classifier does not learn from training texts, so `fit` accepts `None` for `X`. It only reads the label set from `y`, and `clf.fit(None, ["positive", "negative", "neutral"])` gives the same result. The fitted labels are in `clf.classes_`, and `predict` returns one label per text.

The model can only answer with one of the fitted labels. Any other answer counts as a failed sample. [Batch execution and error handling](/docs/batch-execution-and-error-handling) explains what a failed sample becomes.

You can also pass the key to the estimator with `api_key=`, or set it for a block of code with `skllm.config_context`. Keys are never saved with a pickled or exported estimator. See [Credentials and configuration](/docs/credentials-and-configuration).

## Choosing a model

A model name has the form `provider::model_id`. The part before `::` picks the provider, and the part after it is the provider's own model id. A name without a prefix means OpenAI.

```python
from skllm import ZeroShotClassifier

clf = ZeroShotClassifier(model="anthropic::claude-sonnet-5")
clf.fit(None, y)
clf.predict(X)
```

This example needs `pip install scikit-llm[anthropic]` and `ANTHROPIC_API_KEY`. [Models and providers](/docs/models-and-providers) lists every provider and shows how to use a self-hosted endpoint or add your own provider.

## Where to go next

If you used version 1, read [Migrating from v1](/docs/migrating-from-v1) first. Version 2 is a rewrite, and the old class names no longer work.

For classification, continue with [few-shot](/docs/few-shot-classification), [dynamic few-shot](/docs/dynamic-few-shot-classification) and [consensus](/docs/consensus-classification) classification. Other tasks are [structured extraction](/docs/structured-extraction), [named entity recognition](/docs/named-entity-recognition), [summarization](/docs/summarization), [translation](/docs/translation), [rubric scoring](/docs/rubric-scoring), [cluster labeling](/docs/cluster-labeling) and [vectorization](/docs/vectorization).

To change a task's prompt, see [Customizing prompts](/docs/customizing-prompts). To save a fitted estimator or run it in production, see [Saving and loading](/docs/saving-and-loading) and [Serving bundles](/docs/serving-bundles).
