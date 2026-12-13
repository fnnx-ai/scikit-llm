---
title: Credentials and configuration
---

Scikit-LLM looks up keys, endpoints and other connection settings each time it sends a request. It checks four places, in this order:

1. the estimator parameter, such as `api_key=`
2. the innermost active `config_context`
3. the environment variable
4. the built-in default

Scikit-LLM only reads environment variables. It never writes to them.

```python
import skllm
from skllm import ZeroShotClassifier
from skllm.datasets import get_classification_dataset

X, y = get_classification_dataset()

# from the environment, here OPENAI_API_KEY
clf = ZeroShotClassifier().fit(None, y)
clf.predict(X)

# for one block of code
with skllm.config_context(openai_api_key="sk-...", timeout=30.0):
    clf.predict(X)

# on the estimator, which wins over both
ZeroShotClassifier(api_key="sk-...").fit(None, y).predict(X)
```

Each provider reads its own key variable: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `TYPESAFE_API_KEY`, and `GEMINI_API_KEY` or `GOOGLE_API_KEY` for Google. If both Google variables are set, `GEMINI_API_KEY` wins. Any other provider, including a [custom one](/docs/models-and-providers), reads `<PROVIDER>_API_KEY`.

## Scoping settings with config_context

A `config_context` applies to the thread or async task that opened it. Two threads can use different keys at the same time. When the `with` block ends, the previous settings come back.

```python
with skllm.config_context(openai_api_key="sk-team", timeout=30.0):
    with skllm.config_context(timeout=5.0):
        clf.predict(X)  # key sk-team, timeout 5.0
    clf.predict(X)      # key sk-team, timeout 30.0
```

An inner context changes only the settings it names. The others still come from the outer context. A setting passed as `None` or as a blank string is ignored, so `config_context(openai_api_key=os.getenv("KEY"))` does nothing when the variable is not set.

A context also reaches the worker threads that a `predict` call starts inside it.

## Settings

| Setting | Meaning |
| --- | --- |
| `<provider>_api_key` | Key for one provider, such as `openai_api_key` |
| `<provider>_base_url` | Endpoint for one provider |
| `credentials` | Keys by estimator alias |
| `overrides` | Request parameters by estimator alias |
| `client_options` | Extra SDK client arguments, by provider |
| `pricing` | Prices per million tokens, by model |
| `timeout` | Seconds per request, default `60.0` |
| `max_retries` | Retries per request, default `3` |
| `allow_env_fallback` | Whether environment keys may be used |

An unknown setting raises `ValueError`, and a value of the wrong type raises `TypeError`. Both happen when you enter the context.

Most settings come from the innermost context that sets them. `client_options` and `overrides` work differently: they are merged across all active contexts, and inner values win. This way an outer context can set an organization id and an inner one can add a header.

```python
with skllm.config_context(
    client_options={"openai": {"organization": "org-..."}},
    pricing={"gpt-5.6-sol": {"input": 1.25, "output": 10.0}},
):
    clf.predict(X)

clf.usage_.last.cost
```

A price can be keyed by the full `provider::model_id` or by the model id alone. Without a price, the cost stays `None`. [Batch execution and error handling](/docs/batch-execution-and-error-handling) covers cost reports, timeouts and retries.

## Routing credentials by alias

An `alias` gives an estimator a name. Unlike `api_key`, the alias is saved with the estimator. You can use it to target one estimator inside a pipeline, an ensemble or a loaded bundle. An alias uses lowercase letters, digits and `_`, and starts with a letter.

```python
clf = ZeroShotClassifier(alias="team_a").fit(None, y)

with skllm.config_context(
    credentials={"team_a": "sk-a"},
    overrides={"team_a": {"temperature": 0.7}},
):
    clf.predict(X)
```

An estimator with an alias takes its key only from `credentials` or from the variable `SKLLM_CREDENTIAL_<ALIAS>`, for example `SKLLM_CREDENTIAL_TEAM_A`. It never uses the provider key, such as `OPENAI_API_KEY`. If no key is found, the error names the alias. Only the estimator's own `api_key` wins over the alias key.

`overrides` win over the estimator's `model_params`. Parameters that an override does not name keep their stored values.

## Turning off environment keys

`allow_env_fallback=False` stops the environment lookup inside the context. Then only a key passed to the estimator or to `config_context` can authenticate. Use this in a shared service, so a request never uses a key by accident.

```python
with skllm.config_context(allow_env_fallback=False, openai_api_key=key_for_this_request):
    clf.predict(X)
```

To turn it off for the whole process, set `SKLLM_ALLOW_ENV_FALLBACK` to `0`, `false`, `no` or `off`.

## When a key is missing

If no key is found, Scikit-LLM raises `skllm.MissingCredentialError`, a subclass of `RuntimeError`. The message says where you can supply the key. Providers that need no key, such as Ollama and LiteLLM, never raise it.

The error comes during `fit`, `predict` or `transform`, not when you create the estimator. It always stops the whole batch, even with `on_error="fill"`, because every sample would fail the same way.

## Keys are not saved

`api_key` and `base_url` are normal scikit-learn parameters, so `get_params`, `clone` and grid search work with them. They are not saved: a pickled estimator and an `.fnnx` bundle store them as `None`.

A bundle lists the keys it needs instead. The serving process supplies them through `config_context` or environment variables. See [Saving and loading](/docs/saving-and-loading).
