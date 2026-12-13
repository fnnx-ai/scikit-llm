---
title: Few-shot classification
---

A few-shot classifier shows the model labeled examples before it asks about a new text. `fit` stores the labeled texts, and every prediction prompt includes all of them. Use `FewShotClassifier` for one label per text and `MultiLabelFewShotClassifier` for every label that applies.

```python
from sklearn.model_selection import train_test_split
from skllm import FewShotClassifier
from skllm.datasets import get_classification_dataset

X, y = get_classification_dataset()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=9, stratify=y, random_state=0
)

clf = FewShotClassifier()
clf.fit(X_train, y_train)
labels = clf.predict(X_test)
```

Apart from the examples, it works like [zero-shot classification](/docs/zero-shot-classification). That page covers label rules, failed samples, probabilities and repeated votes.

## What fit keeps

`fit` pairs each text with its label, in order. The texts and labels must have the same length, or `fit` raises `ValueError`. The pairs are stored unchanged in `examples_`.

The label set comes from the training labels. A label with no example in the training data can never be predicted. After you fit on a small split, check `clf.classes_` to make sure no label is missing.

## Cost and prompt size

Every prompt includes every example. You pay for the examples again on each text you classify. With nine examples and a thousand texts, the model reads nine thousand examples.

Keep the example set small. Up to ten examples per label is a reasonable limit. More examples make each prompt longer but help less and less. If you have a large labeled set, use [dynamic few-shot classification](/docs/dynamic-few-shot-classification). It keeps the whole set and picks only the closest examples for each text.

To see what a batch cost, read `usage_.last.input_tokens`. See [Batch execution and error handling](/docs/batch-execution-and-error-handling).

## Example order

Models often give more weight to the examples near the end of a prompt. The classifier keeps the examples in the order you fitted them and uses that order in every prompt. If your data is sorted by label, the same label comes last every time. The demo dataset is sorted this way.

Shuffle the data before you fit, and keep the labels balanced. `train_test_split` shuffles by default, and `random_state` makes the order repeatable.

{% callout title="Source" %}
This effect was reported against v1 in [this issue](https://github.com/iryna-kondr/scikit-llm/issues/104). It comes from the models, so it applies to any prompt with a fixed list of examples.
{% /callout %}

## Multiple labels per text

`MultiLabelFewShotClassifier` takes a collection of labels per text and shows each example with all of its labels:

```python
from skllm import MultiLabelFewShotClassifier
from skllm.datasets import get_multilabel_classification_dataset

X, y = get_multilabel_classification_dataset()

clf = MultiLabelFewShotClassifier(max_labels=2)
clf.fit(X, y)
labels = clf.predict(["Arrived two days late, but the packaging was flawless."])
```

The output and `max_labels` work as described in [zero-shot classification](/docs/zero-shot-classification#multiple-labels-per-text).

## Saving a fitted classifier

The stored examples are part of the fitted classifier. When you save it, the training texts and labels go into the file. Credentials do not. If your labeled data is confidential, keep this in mind before you share the file. See [Saving and loading](/docs/saving-and-loading).

## Custom prompts

A custom `prompt_template` for `FewShotClassifier` must use `{labels}`, `{text}` and `{examples}`. For `MultiLabelFewShotClassifier` it must also use `{max_labels}`. The library formats the `{examples}` block itself, so your template controls only the text around it. See [Customizing prompts](/docs/customizing-prompts).
