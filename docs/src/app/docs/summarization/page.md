---
title: Summarization
---

`Summarizer` writes a short summary of each text. It sends one request per text and returns the summaries in input order.

```python
from skllm import Summarizer
from skllm.datasets import get_summarization_dataset

X = get_summarization_dataset()

summarizer = Summarizer(max_words=20)
summaries = summarizer.transform(X)
```

The summarizer is a transformer, so it has `transform` and `fit_transform` but no `predict`. It learns nothing from data. You can call `transform` without calling `fit` first. Calling `fit` only checks the parameters and sends no request.

{% callout title="Changed in v2" %}
In v1, `GPTSummarizer` also accepted `predict`. In v2, use `transform`. See [Migrating from v1](/docs/migrating-from-v1).
{% /callout %}

## Length and focus

`max_words` defaults to 15. The prompt asks the model to stay within that many words, but nothing cuts the answer afterwards. Some summaries can be longer, so check the length if a later step depends on it. To limit generated tokens on the provider side, use `model_params`. See [Models and providers](/docs/models-and-providers).

`focus` names a topic for the summary to concentrate on:

```python
Summarizer(max_words=20, focus="pricing").transform(X)
```

If a text says nothing about the topic, the model writes a general summary. The output does not show which summaries are general.

## Output and failed samples

`transform` returns a one-dimensional numpy array of strings. Whitespace around each answer is removed. An empty input returns an empty array and sends no request.

By default, a sample whose request fails becomes an empty string `""`. The batch shows one warning, and the reasons are kept in `errors_`. An empty answer from the model is also `""`, so use `errors_` to tell the two apart. With `on_error="raise"`, the first failure stops the batch. See [Batch execution and error handling](/docs/batch-execution-and-error-handling).

```python
summaries = summarizer.transform(X)
summarizer.errors_   # (SampleError(index=3, error='...'),)
```

## Summarizing in a pipeline

The summarizer takes texts and returns texts, so it can come before another text transformer. This pipeline summarizes each text and then translates the summary:

```python
from sklearn.pipeline import Pipeline

from skllm import Summarizer, Translator

pipeline = Pipeline(
    [
        ("summarize", Summarizer(max_words=20)),
        ("translate", Translator(output_language="German")),
    ]
)
german_summaries = pipeline.fit_transform(X)
```

Each step sends its own requests. For `n` texts, this pipeline sends `2n` requests.

## Custom prompts

A custom prompt template must use exactly the `{text}`, `{max_words}` and `{focus}` placeholders. The default is `skllm.prompts.SUMMARY`. `{focus}` is filled with a full instruction sentence when a focus is set, and with an empty string when it is not. See [Customizing prompts](/docs/customizing-prompts).
