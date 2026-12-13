---
title: Serving bundles
---

A saved `.fnnx` bundle runs under the [FNNX](https://fnnx.ai) runtime. [Saving and loading](/docs/saving-and-loading) explains what a bundle contains. The serving process needs scikit-llm installed, at the version and with the extras the bundle lists. The code that calls the bundle sends and receives plain JSON.

```python
from fnnx.runtime import Runtime

runtime = Runtime("model.fnnx")

runtime.compute(
    {"X": ["Absolutely worth the price."]},
    {"openai_api_key": "sk-..."},
)
# {'predictions': ['positive']}
```

The first argument holds the input and the second holds the dynamic attributes, which carry keys and per-call settings. The input goes in `X`, and the answer comes back in `predictions`. For most estimators, `X` is a list of strings. For a fitted cluster labeler, it is a list of cluster ids. A failed sample comes back as `null`. The runtime does not convert anything to numpy. That conversion is what [`skllm.load`](/docs/saving-and-loading) adds.

## Dynamic attributes

Each bundle declares the dynamic attributes it accepts when you save it. You can read them from the bundle's manifest.

| Attribute | Carries |
| --- | --- |
| `<provider>_api_key` | key for a provider, e.g. `openai_api_key` |
| `credential_<alias>` | key for an aliased estimator |
| `<provider>_base_url` | provider address |
| `overrides` | generation parameters for this call |

A provider used only by aliased estimators gets no `<provider>_api_key`, because aliased estimators look up their key by alias. A provider without keys, such as Ollama, gets only a base URL.

The bundle rejects any name it did not declare, so a typo fails instead of being ignored:

```python
runtime.compute({"X": ["..."]}, {"temperatura": "0.3"})
# ValueError: Unknown dynamic attribute(s) ['temperatura'].
# This bundle declares ['openai_api_key', 'openai_base_url', 'overrides'].
```

## Generation parameters

`overrides` is a JSON object of generation parameters. They apply on top of the parameters saved in the bundle, for this call only. For a bundle with one estimator, the object is flat. For a pipeline or a consensus classifier, key it by estimator alias, so you can tune one member and leave the others alone. An unknown alias is rejected.

```python
runtime.compute({"X": ["..."]}, {"overrides": {"temperature": 0.2}})

runtime.compute(
    {"X": ["..."]},
    {"overrides": {"careful": {"temperature": 0.9}}},  # bundle with aliased members
)
```

If a gateway cannot send a nested object, send `overrides` as a JSON string instead:

```python
runtime.compute({"X": ["..."]}, {"overrides": '{"temperature": 0.5}'})
```

A bundle with one estimator also accepts each saved parameter as its own attribute. For example, a bundle saved with `model_params={"temperature": 0.3}` accepts a `temperature` attribute. A deployment form can then show it as a separate field. Parameters that were not saved go through `overrides`.

{% callout title="Numbers sent as strings" %}
Deployment platforms often send every attribute as a string. A bundle with one estimator turns number strings back into numbers, so `"0.3"` becomes `0.3`. A parameter saved as a string stays a string. A bundle with several estimators passes their overrides on unchanged.
{% /callout %}

## Where credentials come from

A key passed as a dynamic attribute is used first. Without one, the bundle looks up the key in the serving process's [configuration](/docs/credentials-and-configuration): an active `config_context`, then the environment variable. A process with `OPENAI_API_KEY` set can serve the bundle above with an empty attribute dict.

If no key is found, the call fails with a message that names the attribute and the environment variable:

```text
MissingCredentialError: No credential for the 'openai_api_key' dynamic attribute
of this bundle. Pass it in the call's dynamic attributes, or provide it to the
serving process as OPENAI_API_KEY.
```

With `allow_env_fallback=False`, the message says that the environment is ignored instead. Keys are used for the call only. They are never stored on the estimator.

## Concurrency

`compute` blocks until it returns. `compute_async` runs the same work on the runtime's worker pool, so a server can wait on several calls at once:

```python
answer = await runtime.compute_async({"X": ["..."]}, {})
```

The pool has one worker by default, so concurrent calls run one after another. Raise `n_workers` to run them in parallel:

```python
from fnnx.handlers.local import LocalHandlerConfig

runtime = Runtime("model.fnnx", handler_config=LocalHandlerConfig(n_workers=8))
```

`n_workers` limits how many calls run at once. Inside each call, the estimator's [`max_concurrency`](/docs/batch-execution-and-error-handling) limits how many requests run at once. That value is saved in the bundle and cannot change per call. The two limits multiply.

## Serving over HTTP

The runtime works with any web framework. Load the bundle once at startup and call it for each request:

```python
from fastapi import FastAPI
from fnnx.handlers.local import LocalHandlerConfig
from fnnx.runtime import Runtime
from pydantic import BaseModel

runtime = Runtime("model.fnnx", handler_config=LocalHandlerConfig(n_workers=8))
app = FastAPI()


class Batch(BaseModel):
    texts: list[str]


@app.post("/predict")
async def predict(batch: Batch) -> dict:
    answer = await runtime.compute_async({"X": batch.texts}, {})
    return {"predictions": answer["predictions"]}
```

The empty attribute dict means every key comes from the process environment. To pass keys per request instead, for example from a header, put them in that dict under the names the bundle declares.

{% callout type="warning" title="Load only bundles you trust" %}
Running a bundle runs the code inside it.
{% /callout %}
