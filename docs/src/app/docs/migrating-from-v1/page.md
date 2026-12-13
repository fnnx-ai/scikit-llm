---
title: Migrating from v1
---

v2 is a rewrite with no compatibility layer. The estimators, the configuration and the provider layer all changed. If your code cannot move yet, pin the last v1 release.

```bash
pip install "scikit-llm<2"
```

Most ports come down to three changes. The provider moves from the class name into the model string, so there is one estimator per task. Keys move from `SKLLMConfig` to an estimator parameter, a `config_context` block or the provider's standard environment variable. A failed sample no longer turns into a random label. It gets a fixed fill value, a warning and an entry in `errors_`.

{% callout title="Datasets did not change" %}
`skllm.datasets` keeps its functions, import path and contents.
{% /callout %}

## Installation

v2 needs Python 3.10 or newer. The base install covers OpenAI and any OpenAI-compatible server, Ollama included. Other providers are extras:

```bash
pip install "scikit-llm[anthropic]"   # or google, litellm, typesafe, all
```

The `gguf` and `annoy` extras are gone. pandas is no longer installed for you, but the estimators still accept pandas input.

## Estimators

Drop the provider from the class name and put it in the model string instead. For example, `ZeroShotGPTClassifier`, `ZeroShotClaudeClassifier` and `ZeroShotVertexClassifier` all become `ZeroShotClassifier`, with `model="openai::…"`, `model="anthropic::…"` or `model="google::…"`. All v2 estimators import from `skllm`.

| v1 | v2 |
| --- | --- |
| `ZeroShotGPTClassifier` | `skllm.ZeroShotClassifier` |
| `FewShotGPTClassifier` | `skllm.FewShotClassifier` |
| `DynamicFewShotGPTClassifier` | `skllm.DynamicFewShotClassifier` |
| `MultiLabelZeroShotGPTClassifier` | `skllm.MultiLabelZeroShotClassifier` |
| `MultiLabelFewShotGPTClassifier` | `skllm.MultiLabelFewShotClassifier` |
| `GPTSummarizer` | `skllm.Summarizer` |
| `GPTTranslator` | `skllm.Translator` |
| `GPTExplainableNER` | `skllm.NER` |
| `GPTVectorizer` | `skllm.Vectorizer` |
| `CoTGPTClassifier` | removed |
| Tunable estimators | removed |

The Claude and Vertex classes map the same way. `AnthropicExplainableNER` becomes `NER`. With a Claude model, the dynamic few-shot classifier needs an explicit `vectorizer`, because Anthropic offers no embedding model.

Chain-of-thought classifiers have no successor. To get more reasoning, use a reasoning model and pass `model_params={"reasoning_effort": "high"}`. v2 classifiers return labels only, without the reasoning column.

The tunable estimators (`GPTClassifier`, `MultiLabelGPTClassifier`, `VertexClassifier` and the `Tunable*` classes) are removed with no replacement. Fine-tune with the provider's own tools, then pass the tuned model id to a v2 estimator, for example `model="openai::ft:…"`.

## Parameters

All v2 parameters except the first one (`model`, or `estimators` for the consensus classifier) are keyword-only.

| v1 | v2 |
| --- | --- |
| `key=`, `org=` | `api_key=` (organization: see below) |
| `default_label="Random"` | `default_label=None` |
| `max_labels=5` | `max_labels=None` (no cap) |
| `memory_index=`, `metric=` | removed |
| extra keyword arguments | `model_params={...}` |
| `predict(X, num_workers=4)` | `max_concurrency=4` on the constructor |
| `predict` on text-to-text | `transform` |

`n_examples` and `vectorizer` keep their names on the dynamic few-shot classifier. `max_words`, `focus` and `output_language` keep their names and defaults. The vectorizer's `batch_size` now defaults to 32 instead of 1.

Two features are new on the classifiers. `predict_proba` works on every classifier, and `n_predictors` asks the model several times per sample and takes a vote.

Here is a zero-shot classifier before and after:

```python
# v1
from skllm.config import SKLLMConfig
from skllm.models.gpt.classification.zero_shot import ZeroShotGPTClassifier

SKLLMConfig.set_openai_key("sk-...")

clf = ZeroShotGPTClassifier(model="gpt-4")
clf.fit(None, y)
labels = clf.predict(X, num_workers=4)
```

```python
import skllm
from skllm import ZeroShotClassifier

clf = ZeroShotClassifier(model="openai::gpt-4", max_concurrency=4)

with skllm.config_context(openai_api_key="sk-..."):
    labels = clf.fit(None, y).predict(X)
```

## Changed behavior

**Failed samples.** In v1, an answer that could not be parsed became a random label, which looked like a real prediction. In v2 a failed sample gets the task's fill value, a warning and an entry in `errors_`. The fill value is `default_label` for a classifier (`None` unless you set one), an empty list for a multi-label classifier, an empty string for the summarizer and translator, and the untagged input for NER. To stop the batch at the first failure instead, set `on_error="raise"`. The summarizer and translator raised in v1, so set this to keep the old behavior. See [Batch execution and error handling](/docs/batch-execution-and-error-handling).

**Labels outside the label set.** The answer is constrained to the fitted classes where the provider supports it. A label that is not among them counts as a failed sample.

**Labels must be strings.** `fit` raises a `TypeError` on integer labels. Convert them first, for example with a `LabelEncoder`.

**Multi-label output is a list of lists.** v1 padded each row to `max_labels` with empty strings. v2 returns only the labels for each sample. To get indicator columns for metrics, use `MultiLabelBinarizer`:

```python
from sklearn.preprocessing import MultiLabelBinarizer
from skllm import MultiLabelZeroShotClassifier

clf = MultiLabelZeroShotClassifier().fit(None, y)
predictions = clf.predict(X)  # [["Quality", "Price"], ["Delivery"], []]
indicators = MultiLabelBinarizer(classes=clf.classes_).fit_transform(predictions)
```

**NER output.** `transform` returns the input text with each entity wrapped in a `<LABEL>…</LABEL>` tag. The reasoning envelope, `sparse_output` and `display_predictions` are gone. To render the result, use `skllm.tagging.render_tagged_html`. See [Named entity recognition](/docs/named-entity-recognition).

**Embeddings.** A failed embedding batch always raises, even with `on_error="fill"`.

**Few-shot retrieval.** The dynamic few-shot classifier builds its own scikit-learn nearest-neighbors index per class. You can no longer plug in a memory index.

## Credentials and configuration

`SKLLMConfig` is gone. It wrote keys into `os.environ` for the whole process. v2 never writes the environment. Set keys on the estimator, in a `config_context` block, or in the provider's standard environment variable. A `config_context` block applies only to the current thread or async task.

```python
# v1
from skllm.config import SKLLMConfig

SKLLMConfig.set_openai_key("sk-...")
SKLLMConfig.set_openai_org("org-...")
clf.predict(X)
```

```python
import skllm

with skllm.config_context(
    openai_api_key="sk-...",
    client_options={"openai": {"organization": "org-..."}},
):
    clf.predict(X)
```

| v1 | v2 |
| --- | --- |
| `set_openai_key(k)` | `config_context(openai_api_key=k)` |
| `set_openai_org(org)` | `client_options` (see above) |
| `set_anthropic_key(k)` | `config_context(anthropic_api_key=k)` |
| `set_gpt_url(url)` | `base_url=url` on the estimator |
| `set_azure_api_base(…)` | use `litellm::azure/…` |
| `set_google_project(p)` | removed, use a Gemini API key |
| `set_gguf_*` | removed |

`set_gpt_key` and `set_gpt_org` map the same as their `openai` versions. There is no getter for a key. The context also takes `openai_base_url`, so `reset_gpt_url` is not needed.

| v1 | v2 |
| --- | --- |
| `SKLLM_CONFIG_OPENAI_KEY` | `OPENAI_API_KEY` |
| `SKLLM_CONFIG_OPENAI_ORG` | `OPENAI_ORG_ID` |
| `SKLLM_CONFIG_ANTHROPIC_KEY` | `ANTHROPIC_API_KEY` |
| `SKLLM_CONFIG_GPT_URL` | `OPENAI_BASE_URL` |
| `GOOGLE_CLOUD_PROJECT` | `GEMINI_API_KEY` |
| `SKLLM_CONFIG_AZURE_*` | removed |
| `SKLLM_CONFIG_GGUF_*` | removed |

`GOOGLE_API_KEY` also works for Google. [Credentials and configuration](/docs/credentials-and-configuration) covers the lookup order and the other settings, such as per-estimator keys, timeouts and retries.

## Model strings

A model string is still `provider::model_id`, and a bare id still means OpenAI. The set of providers changed.

| v1 | v2 |
| --- | --- |
| `"gpt-4"` | `"gpt-4"` (OpenAI) |
| `"azure::my-deployment"` | `"litellm::azure/my-deployment"` |
| `"custom_url::my-model"` | `"openai::my-model"` and `base_url=` |
| `"gguf::llama3-8b-q4"` | `"ollama::llama3.2"` |
| Vertex PaLM 2 models | `"google::gemini-3.5-flash"` |

To reach Gemini through Vertex AI, use `litellm::vertex_ai/<model>`. To add your own provider, register a backend with `skllm.register_backend`. See [Models and providers](/docs/models-and-providers).

## Removed modules

| v1 | v2 |
| --- | --- |
| `skllm.models` | removed, import from `skllm` |
| `skllm.llm` | removed, see [providers](/docs/models-and-providers) |
| `skllm.memory` | removed |
| `skllm.prompts.builders` | `prompt_template=` |
| `skllm.prompts.templates` | `skllm.prompts` |
| `skllm.model_constants` | `skllm.core.DEFAULT_CHAT_MODEL` |
| `skllm.utils.rendering` | `skllm.tagging.render_tagged_html` |
| `skllm.utils` | removed |

The base classes and mixins from `skllm.models._base` have no public successor. The default prompts in `skllm.prompts` use different placeholders from v1. See [Customizing prompts](/docs/customizing-prompts). The default embedding model is `skllm.core.DEFAULT_EMBEDDING_MODEL`.

## New in v2

These tasks have no v1 version: [structured extraction](/docs/structured-extraction), [rubric scoring](/docs/rubric-scoring), [cluster labeling](/docs/cluster-labeling) and [consensus classification](/docs/consensus-classification). The `typesafe::` provider is also new. Its models work with the classifiers and the rubric scorer.

A fitted estimator can be saved as a bundle and served without your training code. The bundle never contains your keys. See [Saving and loading](/docs/saving-and-loading). Every estimator also reports token usage in `usage_` and failures in `errors_` after each call.
