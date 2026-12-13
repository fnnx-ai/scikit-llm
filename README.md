<div align="center">
  <img alt="logo" src="https://gist.githubusercontent.com/OKUA1/55e2fb9dd55673ec05281e0247de6202/raw/41063fcd620d9091662fc6473f9331a7651b4465/scikit-llm.svg" height = "250">
</div>

# Scikit-LLM: Scikit-Learn Meets Large Language Models

Scikit-LLM lets you use large language models as scikit-learn estimators. You can
classify, extract, tag, summarize, translate, score and embed text with `fit`,
`predict` and `transform`. It works with OpenAI, Anthropic, Google, Ollama,
TypeSafe and every provider that LiteLLM supports.

> **Version 2 is a full rewrite.** Code written for version 1 does not run
> unchanged. To update your code, read the
> **[migration guide](https://skllm.fnnx.ai/docs/migrating-from-v1)**. To keep
> using version 1, pin `scikit-llm<2`.

## Installation 💾

```bash
pip install scikit-llm
```

The base package works with OpenAI, Ollama and other OpenAI-compatible servers.
For other providers, install an extra: `scikit-llm[anthropic]`,
`scikit-llm[google]`, `scikit-llm[litellm]` or `scikit-llm[typesafe]`.
`scikit-llm[all]` installs all of them. Python 3.10 or newer is required.

## Quick start & Documentation 📚

```python
from skllm import ZeroShotClassifier
from skllm.datasets import get_classification_dataset

X, y = get_classification_dataset()  # 30 movie reviews: positive, negative, neutral

clf = ZeroShotClassifier()  # uses openai::gpt-5.6-sol and reads OPENAI_API_KEY
clf.fit(None, y)            # a zero-shot classifier only needs the labels
labels = clf.predict(X)
```

To use another provider, pass a model name such as
`model="anthropic::claude-sonnet-5"`. The
**[documentation](https://skllm.fnnx.ai)** explains all tasks, credentials, error
handling, and how to save and serve models.

## Support us 🤝

You can support the project in the following ways:

- ⭐ Star Scikit-LLM on GitHub (click the star button in the top right corner)
- 💡 Provide your feedback or propose ideas in the [issues](https://github.com/iryna-kondr/scikit-llm/issues) section or [Discord](https://discord.gg/YDAbwuWK7V)
- 📰 Post about Scikit-LLM on LinkedIn or other platforms

## Citation

You can cite Scikit-LLM using the following BibTeX:

```
@software{ScikitLLM,
  author = {Iryna Kondrashchenko and Oleh Kostromin},
  year = {2023},
  publisher = {fnnx.ai},
  address = {Linz, Austria},
  title = {Scikit-LLM: Scikit-Learn Meets Large Language Models},
  url = {https://github.com/iryna-kondr/scikit-llm }
}
```
