---
title: Translation
---

`Translator` translates each text into one target language. It sends one request per text and returns the translations in input order.

```python
from skllm import Translator
from skllm.datasets import get_translation_dataset

X = get_translation_dataset()   # six sentences in six languages

translator = Translator(output_language="German")
translations = translator.transform(X)
```

`output_language` is the name of the target language, written as plain text. It defaults to `"English"` and must not be empty. You do not set the source language. The model detects it for each text, so one batch can mix languages. The prompt asks the model to return a text that is already in the target language unchanged.

The translator is a transformer, so it has `transform` and `fit_transform` but no `predict`. It learns nothing from data. You can call `transform` without calling `fit` first. Calling `fit` only checks the parameters and sends no request. It works in a pipeline with other text transformers. [Summarization](/docs/summarization) has an example that summarizes and then translates.

## Translation quality

The translator does not check the answer. It does not check the language, the meaning, or whether the text was translated at all. Quality depends on the model and the language pair, so test it on your own data.

{% callout type="warning" title="Untrusted input" %}
Each text is placed inside the prompt. A text that contains instructions can change what the model returns. Treat a translation of untrusted input as model output, not as an exact copy of the source meaning.
{% /callout %}

## Output and failed samples

`transform` returns a one-dimensional numpy array of strings. Whitespace around each answer is removed. An empty input returns an empty array and sends no request.

By default, a sample whose request fails becomes an empty string `""`. The batch shows one warning, and the reasons are kept in `errors_`. An empty answer from the model is also `""`, so use `errors_` to tell the two apart. With `on_error="raise"`, the first failure stops the batch. See [Batch execution and error handling](/docs/batch-execution-and-error-handling).

## Custom prompts

A custom prompt template must use exactly the `{text}` and `{output_language}` placeholders. The default is `skllm.prompts.TRANSLATION`. See [Customizing prompts](/docs/customizing-prompts).
