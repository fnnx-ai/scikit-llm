---
title: Dynamic few-shot classification
---

`DynamicFewShotClassifier` builds a new prompt for each text. It does not show the model the whole training set. Instead, it finds the training examples most similar to the text and shows only those. Each label contributes the same number of examples, so the prompt size stays fixed however large the training set grows.

```python
from skllm import DynamicFewShotClassifier
from skllm.datasets import get_classification_dataset

X, y = get_classification_dataset()

clf = DynamicFewShotClassifier(n_examples=2)
clf.fit(X, y)
labels = clf.predict(X)
```

Everything else works like [few-shot classification](/docs/few-shot-classification): the same prompt, the same label rules, and the same handling of failed samples. Only the choice of examples differs.

## How examples are chosen

At `fit`, the classifier groups the training texts by label and computes an embedding for each text. At prediction time, it embeds each new text. For every label, it then picks the `n_examples` training texts closest to it by cosine distance. `n_examples` defaults to 3. A label with fewer training texts contributes all of them.

A prompt therefore holds at most `n_examples` times the number of labels. Because every label gets its own slots, no label is left out of the prompt, even when a text is much closer to one label than the others.

The distance measure cannot be changed. The closest examples are not always the most helpful. For a text that sits between two labels, they can be hard to classify too.

## Choosing the embedding model

Pass a [`Vectorizer`](/docs/vectorization) as `vectorizer` to choose the embedding model. Without one, the classifier uses its provider's default embedding model. This works for two providers: `openai` uses `openai::text-embedding-3-small`, and `google` uses `google::gemini-embedding-001`. The default vectorizer uses the same key and connection settings as the classifier.

Other providers have no default. Anthropic and `typesafe` offer no embeddings, and for Ollama, LiteLLM and custom backends the model depends on your setup. For these, `fit` raises `ValueError` unless you pass a vectorizer. The embedding provider can differ from the chat provider:

```python
from skllm import DynamicFewShotClassifier, Vectorizer

clf = DynamicFewShotClassifier(
    model="anthropic::claude-sonnet-5",
    vectorizer=Vectorizer(model="openai::text-embedding-3-small"),
)
clf.fit(X, y)
```

A vectorizer you pass keeps its own connection settings. The classifier above needs two keys, one for Anthropic and one for OpenAI. See [Credentials and configuration](/docs/credentials-and-configuration).

{% callout title="Overrides do not apply to embeddings" %}
Overrides set through `config_context(overrides=...)` change only the chat requests. Embedding requests ignore them.
{% /callout %}

## What retrieval costs

`fit` embeds the training set once, in batches of 32 texts. Each call to `predict` or `predict_proba` embeds its texts again before it sends any chat request. Nothing is cached, so calling both methods embeds the same texts twice. With `n_predictors`, all votes for a text share one prompt, so retrieval runs only once per text.

Embedding requests are reported in `clf.vectorizer_.usage_`, not in `clf.usage_`.

If an embedding request still fails after its retries, the whole call stops with an error, even with the default `on_error="fill"`. The error policy applies only to the chat requests.

## Saving a fitted classifier

A fitted classifier holds every training text and its embedding. Both go into a saved file, so the file grows with the training set. See [Saving and loading](/docs/saving-and-loading).
