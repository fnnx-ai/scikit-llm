---
title: Models and providers
---

Every estimator takes a `model` string of the form `provider::model_id`. The prefix picks the provider. The model id goes to that provider unchanged.

```python
from skllm import ZeroShotClassifier

ZeroShotClassifier(model="openai::gpt-5.6-sol")
ZeroShotClassifier(model="anthropic::claude-sonnet-5")
ZeroShotClassifier(model="google::gemini-3.5-flash")
```

A string without `::` means OpenAI, so `"gpt-5"` and `"openai::gpt-5"` are the same model. Text estimators default to `openai::gpt-5.6-sol`, and `Vectorizer` defaults to `openai::text-embedding-3-small`.

The string is checked at `fit` and before each `predict` or `transform`. An empty provider, an empty model id or an unknown prefix raises `ValueError`. For an unknown prefix, the message lists the prefixes you can use.

## Built-in providers

Six providers are built in. Each one loads only when a model string asks for it, so a missing extra causes an error only for its own provider.

| Prefix | Extra | API key variable |
| --- | --- | --- |
| `openai::` | none | `OPENAI_API_KEY` |
| `ollama::` | none | not needed |
| `anthropic::` | `anthropic` | `ANTHROPIC_API_KEY` |
| `google::` | `google` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |
| `litellm::` | `litellm` | read by LiteLLM |
| `typesafe::` | `typesafe` | `TYPESAFE_API_KEY` |

Install an extra with `pip install scikit-llm[<extra>]`.

All providers except TypeSafe generate text. Classification, extraction, tagging and scoring ask them for an answer that matches a JSON schema. Each provider has its own way to do this, and the estimator checks the answer in all cases. An answer that does not match becomes a failed sample.

Anthropic and TypeSafe have no embedding models. `Vectorizer` fails on them. [Dynamic few-shot classification](/docs/dynamic-few-shot-classification) also needs embeddings, so with these providers you pass an embedding model yourself. Do the same for Ollama, LiteLLM and custom providers, because their embedding model depends on your setup.

```python
from skllm import DynamicFewShotClassifier, Vectorizer

DynamicFewShotClassifier(
    model="anthropic::claude-sonnet-5",
    vectorizer=Vectorizer(model="openai::text-embedding-3-small"),
)
```

{% callout title="Google means the Gemini API" %}
The `google::` prefix uses the Gemini API with an API key. Vertex AI uses a different login, so reach it through `litellm::vertex_ai/...`.
{% /callout %}

## TypeSafe models

TypeSafe's System One models, such as `typesafe::jev-latest`, do not generate text. They answer typed questions with probabilities. For this reason they work only with the classifiers and with `RubricScorer`. Any other estimator raises `ValueError` when you fit or use it.

```python
from skllm import ZeroShotClassifier

clf = ZeroShotClassifier(model="typesafe::jev-latest")
```

With a TypeSafe model, `predict_proba` returns the model's own probabilities, and `predict` picks the most probable class. A multi-label classifier returns every label with a probability above one half. Some options from other providers do not apply:

- `n_predictors` and `prompt_template` must stay unset.
- A classifier can have at most 255 classes.
- A rubric scale must be two whole numbers at most 9 apart, such as `(1, 10)`. The default `(0, 10)` is too wide.

`RubricScorer` treats each whole number of the scale as one level and returns the probability-weighted average level.

## Custom endpoints

Any OpenAI-compatible server works with `openai::` and a `base_url`. Use the model id that the server expects.

```python
from skllm import Summarizer

Summarizer(model="openai::my-model", base_url="http://localhost:8000/v1")
```

You can also set the URL with `config_context(openai_base_url=...)` or with the provider's environment variable, such as `OPENAI_BASE_URL` or `ANTHROPIC_BASE_URL`. [Credentials and configuration](/docs/credentials-and-configuration) gives the full lookup order.

Ollama uses its OpenAI-compatible endpoint at `http://localhost:11434/v1` by default. Set `OLLAMA_HOST` to use another server. A host without a port gets port 11434, and `/v1` is added when missing, so `OLLAMA_HOST=my-server` becomes `http://my-server:11434/v1`. Ollama needs no key. If a proxy in front of it asks for one, pass it with `api_key=` or `OLLAMA_API_KEY`.

```python
Summarizer(model="ollama::llama3.2")
```

Azure OpenAI, Bedrock and Vertex AI work through `litellm::`, with LiteLLM's own model names. LiteLLM reads the credentials for these services from the environment itself, for example `AZURE_API_KEY` or the `AWS_*` variables. A key you pass with `api_key=` or `LITELLM_API_KEY` is forwarded to LiteLLM.

```python
Summarizer(model="litellm::azure/my-deployment")
Summarizer(model="litellm::vertex_ai/gemini-3.5-flash")
```

## Request parameters

`model_params` passes extra parameters to the provider, such as temperature, token limits or reasoning effort. Scikit-LLM does not check them. A parameter the provider does not accept gives the provider's own error.

```python
ZeroShotClassifier(
    model="openai::gpt-5",
    model_params={"reasoning_effort": "high"},
)
```

Scikit-LLM adds `temperature: 0` to requests, and `reasoning_effort: "none"` for OpenAI models, unless you set them yourself. TypeSafe gets neither. If a model rejects one of these defaults, Scikit-LLM removes it and sends the request again. It remembers this for that model until the process ends. Your own `model_params` are never removed.

Sampled voting with `n_predictors` drops the temperature default so the votes can differ. See [Zero-shot classification](/docs/zero-shot-classification). To change parameters from outside the estimator, use `config_context(overrides=...)`, described in [Credentials and configuration](/docs/credentials-and-configuration).

## Adding your own provider

Register a backend object under a new prefix with `skllm.register_backend`. A prefix uses lowercase letters, digits, `_` and `-`, and starts with a letter. Registering an existing prefix replaces it, including built-in ones.

The shortest way to write a backend is to subclass `BaseBackend` and implement `_chat` and `_structured`. Add `_embed` if the provider has embeddings. Without it, embedding requests raise `BackendError`. The base class handles credentials, the endpoint, timeouts, retries and the default parameters.

```python
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import skllm
from skllm.backends import BaseBackend, Message, ResolvedConnection, Response


class MyCorpBackend(BaseBackend):
    provider: ClassVar[str] = "mycorp"
    credential_env_var: ClassVar[str | None] = "MYCORP_API_KEY"
    transient_errors: ClassVar[tuple[type[BaseException], ...]] = (TimeoutError,)

    def _chat(
        self,
        model: str,
        messages: Sequence[Message],
        params: dict[str, Any],
        settings: ResolvedConnection,
    ) -> Response[str]:
        ...

    def _structured(
        self,
        model: str,
        messages: Sequence[Message],
        schema: Mapping[str, Any],
        params: dict[str, Any],
        settings: ResolvedConnection,
    ) -> Response[Any]:
        ...


skllm.register_backend("mycorp", MyCorpBackend())
skllm.ZeroShotClassifier(model="mycorp::internal-1")
```

Each method returns a `Response` with the content and a `Usage` record of requests and tokens. Scikit-LLM uses that record for its [usage and cost reports](/docs/batch-execution-and-error-handling).

`transient_errors` lists the exceptions that are worth a retry. Only these are retried. `credential_env_var` names the API key variable, and a saved bundle lists it as a required secret. Set it to `None` if the provider needs no key.

To see which prefixes are registered, call `available_providers()` from `skllm.backends`.
