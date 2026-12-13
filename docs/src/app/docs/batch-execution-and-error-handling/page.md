---
title: Batch execution and error handling
---

A `predict` or `transform` call sends a batch of requests, usually one per sample. Some estimators also send requests during `fit`: `ClusterLabeler` names its clusters there, and `DynamicFewShotClassifier` embeds its training texts. All estimators run batches, report failures and count usage in the same way.

## Concurrency

Requests in a batch run in parallel. `max_concurrency` sets how many can run at once. The default is 8. Results always come back in input order.

```python
from skllm import ZeroShotClassifier
from skllm.datasets import get_classification_dataset

X, y = get_classification_dataset()

clf = ZeroShotClassifier(max_concurrency=16)
clf.fit(None, y)
labels = clf.predict(X)
```

By default (`verbose=1`), a progress bar shows for batches of two or more requests. Set `verbose=0` to hide it.

The limit counts requests, not always samples. `Vectorizer` sends `batch_size` texts in one request. With `n_predictors`, a classifier asks each sample several times, and the limit covers all of those requests together. `ConsensusClassifier` runs its member classifiers in parallel, and each member uses its own limit.

## Timeouts and retries

Set these with `config_context`, not on the estimator.

```python
import skllm

with skllm.config_context(timeout=30.0, max_retries=5):
    labels = clf.predict(X)
```

`timeout` applies to each request and defaults to 60 seconds. `max_retries` defaults to 3, so a request gets up to four attempts. With `max_retries=0` it gets exactly one.

Only temporary errors are retried: timeouts, connection errors, rate limits and server errors. Other errors fail on the first attempt. The wait between attempts starts at half a second and doubles each time, up to 30 seconds. If the provider sends a `Retry-After` header, Scikit-LLM waits that long instead, also up to 30 seconds.

A sample fails only after all its attempts fail.

## Error policy

`on_error` decides what happens to a sample that fails. With the default `"fill"`, the sample gets a fill value, the batch finishes, and the failure is reported. With `"raise"`, the first failure stops the batch and its exception is raised. You get no partial result.

```python
clf = ZeroShotClassifier(on_error="raise")
```

A sample also fails when the answer cannot be used. Examples are a label that is not in `classes_`, a score that is not a number, a record that does not match the schema, or an NER result that changed more than whitespace in the text. These failures raise `BackendError`.

A failed sample gets these fill values:

- Single-label classifiers, including `ConsensusClassifier`: `default_label`, which is `None` unless you set it.
- Multi-label classifiers: an empty list.
- `Summarizer` and `Translator`: an empty string.
- `StructuredExtractor`: `None`.
- `RubricScorer`: `NaN`.
- `NER`: the input text without tags.

In `predict_proba`, a failed sample gets a row of zeros.

Two cases always stop the batch, even with `"fill"`. A `MissingCredentialError` stops it because every sample would fail the same way. `Vectorizer` and `ClusterLabeler` also always raise, because an empty vector or an empty cluster name would look like a real result to the next step.

## Failure and usage reports

After each call, the estimator updates two reports: `errors_` and `usage_`. They always describe the most recent call.

```python
labels = clf.predict(X)
# UserWarning: ZeroShotClassifier: 1 of 30 samples failed and were filled;
# see the errors_ attribute for the reasons.

clf.errors_
# (SampleError(index=17, error="BackendError: The model answered 'mixed', which is
#  not one of the fitted classes ['negative', 'neutral', 'positive']."),)
```

A batch with failures gives one warning, which points to your line of code. `errors_` holds one entry per failed sample, with its position in the batch and the reason as text. When a batch stops with an exception, `errors_` is empty.

`usage_.last` covers the most recent call. `usage_.total` adds up all calls since the estimator was created.

```python
clf.usage_.last
# UsageRecord(requests=29, input_tokens=8140, output_tokens=87, failures=1, cost=None)
clf.usage_.total
```

Only responses that arrived are counted. In this example, 30 samples with one failure give 29 requests and one failure. A batch that stops with an exception still records the requests it completed. Threads that share one estimator do not mix up each other's `last` record.

`ClusterLabeler.transform` sends no requests, because cluster names are chosen during `fit`. Its `last` record is empty. `ConsensusClassifier` sends no requests itself and reports the sum of its members' usage.

## Cost estimates

`cost` stays `None` until you set prices. Give prices per million tokens, keyed by the full `provider::model_id` or by the model id alone.

```python
with skllm.config_context(pricing={"gpt-5.6-sol": {"input": 1.25, "output": 10.0}}):
    clf.predict(X)

clf.usage_.last.cost
```

The cost is input tokens times the input price, plus output tokens times the output price, divided by one million. It does not include cached-input discounts, batch pricing or free tiers. A cost of `0.0` with a price set means the provider reported no token counts.

Scikit-LLM has no built-in price list, because published prices change.

## Tracing

Each request creates one OpenTelemetry span from the tracer named `scikit-llm`. A span has these attributes:

- `gen_ai.operation.name`: `chat` for text requests, `embeddings` for embeddings, `evaluate` for TypeSafe models
- `gen_ai.provider.name` and `gen_ai.request.model`
- `gen_ai.usage.input_tokens` and `gen_ai.usage.output_tokens`
- `gen_ai.usage.cost`, when a price is set

Scikit-LLM does not depend on OpenTelemetry and does not set up tracing. Spans appear only when your application has OpenTelemetry installed and a tracer provider configured.
