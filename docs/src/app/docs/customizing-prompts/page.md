---
title: Customizing prompts
---

Each estimator that calls a chat model builds its request from a prompt template. Pass `prompt_template` to replace the default one. The template is a Python format string. The filled-in result goes to the model as a single user message, with no system message, so the template holds all the instructions the model gets.

Two estimators take no template: `Vectorizer`, which calls an embedding model, and `ConsensusClassifier`, which only combines the votes of other classifiers. `typesafe::` models also take no template. They answer typed questions, so the estimator raises a `ValueError` if you set one.

## Default templates

The default templates are in `skllm.prompts`. Print one to use it as a starting point:

```python
from skllm.prompts import ZERO_SHOT_SINGLE_LABEL

print(ZERO_SHOT_SINGLE_LABEL)
```

| Estimator | Default | Placeholders |
| --- | --- | --- |
| `ZeroShotClassifier` | `ZERO_SHOT_SINGLE_LABEL` | `labels`, `text` |
| `FewShotClassifier` | `FEW_SHOT_SINGLE_LABEL` | `labels`, `text`, `examples` |
| `DynamicFewShotClassifier` | `FEW_SHOT_SINGLE_LABEL` | `labels`, `text`, `examples` |
| `MultiLabelZeroShotClassifier` | `ZERO_SHOT_MULTI_LABEL` | `labels`, `text`, `max_labels` |
| `MultiLabelFewShotClassifier` | `FEW_SHOT_MULTI_LABEL` | `labels`, `text`, `max_labels`, `examples` |
| `StructuredExtractor` | `EXTRACTION` | `text` |
| `NER` | `NER_TAGGING` | `entities`, `text` |
| `RubricScorer` | `RUBRIC_SCORING` | `rubric`, `text`, `minimum`, `maximum` |
| `Summarizer` | `SUMMARY` | `text`, `max_words`, `focus` |
| `Translator` | `TRANSLATION` | `text`, `output_language` |
| `ClusterLabeler` | `CLUSTER_NAMING` | `texts` |

## What each placeholder contains

`{text}` is one input sample, unchanged. Most other placeholders are text that the estimator builds from its settings or training data:

- `{labels}` lists the fitted classes, one `- label` line each.
- `{examples}` holds the demonstrations, each in a fenced block followed by its labels. The few-shot classifiers use the whole training set. The dynamic few-shot classifier uses the examples it retrieved for that sample.
- `{entities}` lists the entity types, one line each, with the tag that marks the entity and its description.
- `{texts}` holds sample texts from one cluster, each in a fenced block.
- `{focus}` is a full sentence when a focus is set, and an empty string when it is not. Place it where a sentence fits.

To see the exact text, call the matching helper in `skllm.prompts`: `render_labels`, `render_examples`, `render_entities`, `render_exemplars` or `render_focus`.

The rest are plain values. `{max_labels}` is the label limit, or the number of classes when no limit is set. `{max_words}`, `{output_language}` and `{rubric}` are the values you passed. `{minimum}` and `{maximum}` are floats, so the default scoring template writes them as `{minimum:g}` to show `0` instead of `0.0`.

## Validation

A template must use all of the estimator's placeholders and no others. The estimator checks this in `fit`, and again before each `predict` or `transform`, so a mistake shows up before any request is sent.

```python
from skllm import ZeroShotClassifier

ZeroShotClassifier(prompt_template="Classify {text}").fit(None, ["positive", "negative"])
# ValueError: Invalid prompt_template for ZeroShotClassifier: missing ['labels']
# placeholders. The template must use exactly ['labels', 'text'].
```

Unnamed fields such as `{}` or `{0}` are also rejected. To write a literal brace, double it: `{{` or `}}`. A placeholder with a format spec, such as `{minimum:g}`, counts as a use of that placeholder.

## Writing your own template

Here the categories are support ticket types, and the template tells the model what to judge:

```python
from skllm import ZeroShotClassifier

tickets = [
    "Charged twice for the March invoice and the second one has not been refunded.",
    "The export button does nothing on Firefox. Works in Chrome.",
]

TICKET_PROMPT = """\
Assign the support ticket to exactly one of these categories:
{labels}

Judge what the customer needs, not how upset they sound. A ticket that reports
something working incorrectly is a bug report even when it asks for a refund.

Ticket:
---
{text}
---
"""

clf = ZeroShotClassifier(prompt_template=TICKET_PROMPT)
clf.fit(None, ["billing", "bug report", "feature request"])
labels = clf.predict(tickets)
```

{% callout type="warning" title="Keep the sample apart from the instructions" %}
The default templates put `{text}` inside a fence or between delimiters, like the `---` lines above. Without them, a sample that reads like an instruction may be followed instead of processed.
{% /callout %}

The template is a normal constructor parameter, so `get_params`, `set_params` and `clone` keep it. A saved bundle stores it too, and a served bundle always uses the template it was saved with. See [Saving and loading](/docs/saving-and-loading).

## What a template cannot change

The template does not set the shape of the answer. Classifiers, the rubric scorer and the structured extractor get their answers through the provider's structured output mode, with a JSON schema that the estimator builds. Asking for a different format in the template does not change what is parsed. It only conflicts with the schema.

Some checks also run on the answer, whatever the template says. A classifier rejects a label outside its label set. The rubric scorer clips a score to its scale. NER rejects an output whose text differs from the input by more than whitespace. If your template asks for something these checks reject, every sample fails. See [Batch execution and error handling](/docs/batch-execution-and-error-handling).

Temperature, token limits and reasoning effort go in `model_params`, not in the template. See [Models and providers](/docs/models-and-providers).
