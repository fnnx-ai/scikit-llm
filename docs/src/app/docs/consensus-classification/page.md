---
title: Consensus classification
---

`ConsensusClassifier` asks a panel of classifiers about each text and takes the majority answer. The ensemble has no model of its own. You set the model, key and prompt on each member, so one panel can mix providers, models and prompting methods.

```python
from skllm import ConsensusClassifier, FewShotClassifier, ZeroShotClassifier
from skllm.datasets import get_classification_dataset

X, y = get_classification_dataset()

clf = ConsensusClassifier([
    ZeroShotClassifier(model="openai::gpt-5.6-sol"),
    ZeroShotClassifier(model="anthropic::claude-sonnet-5"),
    FewShotClassifier(model="google::gemini-3.5-flash"),
])
clf.fit(X, y)
labels = clf.predict(X)
```

Members must be single-label classifiers: [zero-shot](/docs/zero-shot-classification), [few-shot](/docs/few-shot-classification) or [dynamic few-shot](/docs/dynamic-few-shot-classification). Any other object, including a multi-label classifier, raises `TypeError`. An empty panel raises `ValueError`.

`fit` fits a copy of each member on the same data, one after another. The classifiers you passed stay unchanged, and the fitted copies are in `estimators_`. Each member fits in its usual way. A zero-shot member ignores the texts, so a panel of only zero-shot members can be fitted with `fit(None, y)`.

## How the vote works

`predict` sends the whole batch to all members at the same time. Each member gives one vote per text, and the label with the most votes wins. If two labels tie, the label chosen by the earlier member in the list wins. The same panel therefore gives the same result on every run.

`predict_proba` returns one row per text and one column per label. Each value is that label's share of the votes cast. These are vote shares, not calibrated probabilities. With three equal members, a value can only be 0, 1/3, 2/3 or 1. A text that got no votes has a row of zeros.

A panel of three members sends three times as many requests as one classifier. It helps only when the members make different mistakes. To take several votes from a single model instead, use `n_predictors` on that classifier.

## Weighting members

`weights` gives each member a positive weight. You need one weight per member. By default, all members count equally.

```python
clf = ConsensusClassifier(
    [
        ZeroShotClassifier(model="openai::gpt-5.6-sol"),
        ZeroShotClassifier(model="anthropic::claude-sonnet-5"),
        ZeroShotClassifier(model="google::gemini-3.5-flash"),
    ],
    weights=[1.0, 2.0, 1.0],
)
```

Here the second member counts as two votes. Only the ratio between weights matters.

## Failed samples

When a member fails on a text, it fills the text with its own `default_label`. By default that value is `None`, and the ensemble skips the vote. The other members then decide the text.

{% callout type="warning" title="Do not set default_label on members" %}
If a member has a string `default_label`, it votes for that label on every text it failed. Enough failures can give that label the majority. Set `default_label` on the ensemble instead. It applies only when no member voted.
{% /callout %}

If no member votes for a text, the ensemble treats it as failed. By default the text gets the ensemble's `default_label`, a warning is shown, and the failure is recorded in `errors_`. With `on_error="raise"` on the ensemble, the call stops with a `BackendError`. A member with `on_error="raise"` stops the whole ensemble call when it fails. See [Batch execution and error handling](/docs/batch-execution-and-error-handling).

The ensemble sends no requests itself. Its `usage_` adds up what the members spent, and each member also keeps its own report.

## Configuring members

The ensemble does not accept `model`, `model_params`, `prompt_template`, `api_key`, `base_url` or `alias`. Set these on the members. Give a member an `alias` to set its key and generation settings by name with `config_context`:

```python
from skllm import ConsensusClassifier, ZeroShotClassifier, config_context

clf = ConsensusClassifier([
    ZeroShotClassifier(model="openai::gpt-5.6-sol", alias="fast"),
    ZeroShotClassifier(model="anthropic::claude-sonnet-5", alias="careful"),
])

with config_context(
    credentials={"fast": "sk-...", "careful": "sk-ant-..."},
    overrides={"careful": {"temperature": 0.2}},
):
    clf.fit(X, y)
    predictions = clf.predict(X)
```

A member with an alias gets its key only through that alias. Each alias needs an entry in `credentials` or its own environment variable. Members without an alias use their provider's usual key. Aliases are kept in a saved file, so you can still tune each member after deployment. See [Credentials and configuration](/docs/credentials-and-configuration).
