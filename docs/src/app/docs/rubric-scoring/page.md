---
title: Rubric scoring
---

`RubricScorer` scores each text against a rubric you write in plain language. The model reads the rubric and one text, then answers with a number. `predict` returns one float per text.

```python
from skllm import RubricScorer

replies = [
    "Sorry about that. I refunded order 41205 in full. The money is back on your "
    "card within three to five business days.",
    "Please consult the FAQ.",
    "Thanks for flagging this. The parcel went to your old address, so I "
    "reshipped it this morning and waived the shipping fee.",
]

scorer = RubricScorer(
    rubric=(
        "How far the reply resolves the customer's problem.\n"
        "1: no answer, or the customer is sent elsewhere.\n"
        "3: the problem is acknowledged and a next step is named.\n"
        "5: the problem is settled, and what happens next is stated concretely."
    ),
    scale=(1, 5),
)

scores = scorer.predict(replies)  # array([5., 1., 5.])
```

The scorer learns nothing from data. You can call `predict` without `fit`, and you can [save](/docs/saving-and-loading) a scorer right after you create it. You choose the model and supply credentials as for every other estimator. See [Models and providers](/docs/models-and-providers) and [Credentials and configuration](/docs/credentials-and-configuration).

## Write the rubric

The rubric is required. If it is missing or blank, the scorer raises `ValueError` before it sends any request. The library adds no structure to the rubric. The prompt around it gives the scale and tells the model to judge by the rubric alone and to use the whole range. A rubric that says what each level requires, like the one above, gives the model the least room to guess.

Keep one criterion per rubric. Then you can compare the score with a human rating of the same criterion. If you need to judge two criteria, use two scorers.

To change the prompt around the rubric, see [Customizing prompts](/docs/customizing-prompts). The template uses the placeholders `{rubric}`, `{text}`, `{minimum}` and `{maximum}`.

## Set the scale

The scale is a `(minimum, maximum)` pair, and the default is `(0, 10)`. Both ends must be finite numbers, and the minimum must be below the maximum. Any other value raises `TypeError` or `ValueError`.

Scores are floats, so an answer of 7.5 stays 7.5. A score outside the scale is moved to the nearest end. For example, an answer of 15 on a `(0, 10)` scale comes back as 10.

## System One models

The scorer also works with System One models from the `typesafe::` provider. These models do not write an answer. They rate the text on fixed levels, one level for each whole number of the scale, and the score is the probability-weighted average of those levels.

For this reason the scale must be two whole numbers with at most 10 levels, such as `(1, 10)` or `(1, 5)`. The default `(0, 10)` has 11 levels, so you must set the scale. A System One model also takes no prompt template. Setting one raises `ValueError`.

```python
scorer = RubricScorer(
    "typesafe::jev-latest",
    rubric="How far the reply resolves the customer's problem.",
    scale=(1, 5),
)
```

## Failed samples

The model must answer with a number. Any other answer counts as a failed sample. With the default `on_error="fill"`, a failed sample scores `NaN`. The scorer warns once per batch with the number of filled samples and records each failure in `errors_`. With `on_error="raise"`, the first failure stops the batch. [Batch execution and error handling](/docs/batch-execution-and-error-handling) covers both modes.

scikit-learn metrics do not accept `NaN`. Remove the failed samples before you compare scores:

```python
import numpy as np

scores = scorer.predict(replies)
usable = ~np.isnan(scores)
scores[usable].mean()
```

## Repeatability

A score is a model's judgment, not a measurement. It also depends on the rubric text, the scale and the model. If you change any of them, the scores move, so do not mix scores from different setups or reuse a threshold you picked under an old one.

With a text model, the library asks for temperature 0 wherever the provider accepts it, so repeated runs mostly agree. To see how much the judge varies, raise the temperature and score the same texts several times. This multiplies the cost by the number of runs.

```python
import numpy as np

scorer.set_params(model_params={"temperature": 0.7})
runs = np.vstack([scorer.predict(replies) for _ in range(5)])

runs.mean(axis=0)  # the score to use
runs.std(axis=0)   # how much the runs disagree
```

A wide spread usually means the model reads the rubric as ambiguous. Fix the rubric text rather than averaging the spread away.

{% callout title="Agreement is not correctness" %}
Even at temperature 0, providers do not guarantee the same answer twice. A small spread shows that the judge agrees with itself. It does not show that the scores are right.
{% /callout %}

## Check the judge against human scores

The scorer is a scikit-learn regressor, so `score(X, y)` returns the R² of its scores against reference scores. Run it on a few texts that a person already rated. This shows whether the model reads the rubric the way you meant it.

```python
human = [5.0, 1.0, 4.0]

scorer.score(replies, human)
```

`score` calls `predict`, so it sends requests and costs money. It raises an error if any sample failed and scored `NaN`.
