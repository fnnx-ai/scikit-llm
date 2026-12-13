---
title: Zero-shot classification
---

A zero-shot classifier gives each text one of a fixed set of labels. It needs no labeled examples. The model sees only the list of labels and the text. Use `ZeroShotClassifier` for one label per text and `MultiLabelZeroShotClassifier` for every label that applies.

```python
from skllm import ZeroShotClassifier
from skllm.datasets import get_classification_dataset

X, y = get_classification_dataset()

clf = ZeroShotClassifier()
clf.fit(None, y)
labels = clf.predict(X)
```

The default model is `openai::gpt-5.6-sol`, and it reads its key from `OPENAI_API_KEY`. See [Models and providers](/docs/models-and-providers) for other models and [Credentials and configuration](/docs/credentials-and-configuration) for other ways to pass a key.

## Fitting on the label set

The classifier ignores the texts you pass to `fit`, so `None` works. It reads only the labels and keeps their sorted unique set. You can pass a full column of training labels or name each label once:

```python
clf = ZeroShotClassifier().fit(None, ["positive", "negative", "neutral"])
clf.classes_
# ['negative', 'neutral', 'positive']
```

Labels must be strings, or `fit` raises `TypeError`. The model can only answer with a fitted label. An answer outside the set counts as a failed sample.

## Label wording

The labels are the whole task description, so their wording affects accuracy. Write them as plain language that explains itself. A code such as `SEM_POS` tells the model little. A full phrase tells it more:

```python
opaque = ["SEM_POS", "SEM_NEG", "SEM_NEU"]

descriptive = [
    "the semantics of the provided text is positive",
    "the semantics of the provided text is negative",
    "the semantics of the provided text is neutral",
]
```

Predictions use the labels as written. Map them back to short codes with a dictionary if you need to.

## Failed samples

By default, a failed sample gets `default_label`, and a warning tells you how many samples failed. This default is `None`, which keeps failures apart from real predictions. The reasons for each failure are in `errors_`:

```python
clf = ZeroShotClassifier(default_label="neutral").fit(None, y)
labels = clf.predict(X)
clf.errors_
# (SampleError(index=3, error='BackendError: ...'),)
```

Set `on_error="raise"` to stop the whole batch at the first failure instead. [Batch execution and error handling](/docs/batch-execution-and-error-handling) has the details.

{% callout title="Changed in v2" %}
In v1, `default_label` was `"Random"`, which picked a label at random. A failed sample then looked like a real prediction. In v2 the fill is `None` unless you set a label, and every failure is recorded.
{% /callout %}

## Probabilities and repeated votes

`predict_proba` returns one row per text and one column per label, in the order of `classes_`. Each value is the share of votes that label received. By default the model answers each text once, so every row holds a single 1. A failed sample gets a row of zeros.

Set `n_predictors` to ask the model several times per text. These calls use sampling, so the answers can differ. The label with the most votes wins, and a tie goes to the label that comes first in `classes_`. A sample fails only if every call for it fails.

```python
clf = ZeroShotClassifier(n_predictors=5).fit(None, y)
labels = clf.predict(X)
proba = clf.predict_proba(X)
```

Five votes cost five times as many requests. If you also set `temperature` to 0 in `model_params`, `fit` raises `ValueError`, because every vote would be the same.

With a System One model such as `typesafe::jev-latest`, the probabilities come from the model itself and are calibrated. One call per text is enough, so `n_predictors` raises `ValueError` with these models. They also do not accept a custom prompt.

{% callout title="Each method sends its own requests" %}
`predict` and `predict_proba` do not share results. If you call both on the same texts, you pay for the batch twice.
{% /callout %}

## Multiple labels per text

`MultiLabelZeroShotClassifier` gives each text every label that applies. Its `y` holds a collection of labels per row, and the label set is the union of all rows:

```python
from skllm import MultiLabelZeroShotClassifier
from skllm.datasets import get_multilabel_classification_dataset

X, y = get_multilabel_classification_dataset()

clf = MultiLabelZeroShotClassifier(max_labels=3)
clf.fit(None, y)
labels = clf.predict(X)
# [['Quality', 'Packaging'], ['Delivery'], ...]
```

You can also fit on one row that lists every label: `fit(None, [candidate_labels])`. The result has one list of labels per text, and the lists can differ in length. `max_labels` limits how many labels one text can get. Without it, a text can get every label.

A failed sample gets an empty list. This classifier has no `default_label`, so check `errors_` to tell a failure from a text that got no labels.

With `n_predictors`, a label is kept only if more than half of the votes include it. In `predict_proba`, each label gets its own share of the votes, so a row does not have to sum to one.

## Scoring multi-label results

Most multi-label metrics need a 0/1 matrix instead of label lists. `MultiLabelBinarizer` converts both the true labels and the predictions. Pass `classes=clf.classes_` to keep the same column order as `predict_proba`:

```python
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

binarizer = MultiLabelBinarizer(classes=clf.classes_)
y_true = binarizer.fit_transform(y)
y_pred = binarizer.transform(labels)

f1_score(y_true, y_pred, average="micro")
```

A failed sample becomes a row of zeros and scores as a prediction with no labels. To keep failures out of the score, drop the indices listed in `errors_` first.

## Custom prompts

Pass `prompt_template` to replace the default prompt. For `ZeroShotClassifier` the template must use `{labels}` and `{text}`. For `MultiLabelZeroShotClassifier` it must also use `{max_labels}`. See [Customizing prompts](/docs/customizing-prompts).
