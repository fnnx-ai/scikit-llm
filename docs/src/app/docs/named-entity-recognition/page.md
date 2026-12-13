---
title: Named entity recognition
---

`NER` marks entity mentions in a text with XML tags. Each tag is named after the entity label. You get one tagged string per input text, in input order, as a numpy array.

```python
from skllm import NER

ner = NER(
    entities={
        "PER": "a person",
        "ORG": "a company or institution",
        "LOC": "a city, region or country",
    }
)

tagged = ner.transform(["Tim Cook opened an Apple store in Berlin."])
tagged[0]
# '<PER>Tim Cook</PER> opened an <ORG>Apple</ORG> store in <LOC>Berlin</LOC>.'
```

The estimator learns nothing from data. You can call `transform` without calling `fit` first. Calling `fit` only checks the parameters.

{% callout title="Changed in v2" %}
`GPTExplainableNER` and `AnthropicExplainableNER` are replaced by `NER`. The model string selects the provider. The reasoning output, `sparse_output` and `display_predictions` are removed. See [Migrating from v1](/docs/migrating-from-v1).
{% /callout %}

## Declaring the entities

The `entities` dictionary maps each label to a description. The label becomes the tag name. The description is all the model knows about the category, so make it specific. For example, `"a company, agency or institution, but not a product name"` gives the model more to work with than `"organization"`.

A label must be a valid XML tag name. It starts with a letter or underscore, followed by letters, digits, `_`, `.` or `-`. Every description must be non-empty. Two labels that differ only in case are rejected, because tags in the answer are matched without regard to case. These checks run on the first `fit` or `transform` and raise `ValueError`.

A custom prompt template uses the `{entities}` and `{text}` placeholders. See [Customizing prompts](/docs/customizing-prompts).

## How the output is built

The model repeats each text with tags added. Any provider with a chat model can do this. See [Models and providers](/docs/models-and-providers).

scikit-llm then rebuilds the output from your original text and adds the tags in the same places. If you remove the tags from a result, you get the input back exactly, including its whitespace. Tags are never nested and never overlap, so a regular expression is enough to read them:

```python
import re

re.findall(r"<ORG>(.*?)</ORG>", tagged[0])
# ['Apple']
```

Only tags that name a declared label count as tags. Other angle brackets in your text stay as they are.

## Failed samples

A sample fails when its request fails, or when the model changed anything other than whitespace and tags. A failed sample is filled with its own input text, without tags. The output keeps one string per input, but a failed sample looks the same as a text with no entities. Check `errors_` to find failed samples and the reasons:

```python
ner.errors_
# (SampleError(index=1, error="BackendError: The model's answer does not reproduce
#  the text sample: tagging may only add tags, and every other character must
#  survive unchanged."),)
```

By default the batch also shows one warning with the number of failed samples. With `on_error="raise"`, the first failure stops the batch. See [Batch execution and error handling](/docs/batch-execution-and-error-handling).

## Displaying tagged text

`render_tagged_html` turns tagged texts into HTML. Each entity is shown as a colored badge with its label, and a legend above the text lists the labels and descriptions. In a notebook the result displays inline. Elsewhere it is a string you can write to a file.

```python
from skllm.tagging import render_tagged_html

render_tagged_html(tagged, ner.entities)
```

Pass the same `entities` dictionary that you gave the estimator. Several texts are shown one after another, separated by a line.

{% callout title="Pass a list, not a single string" %}
A single string raises `TypeError`. To show one text, pass `tagged[:1]` instead of `tagged[0]`.
{% /callout %}
