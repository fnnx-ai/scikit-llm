---
title: Cluster labeling
---

`ClusterLabeler` gives a name to each cluster that another model found. It does not cluster anything itself. You pass the texts and the cluster ids your clusterer assigned. The labeler then shows the model a few texts from each cluster and asks what topic they share. This costs one request per cluster, not one per text.

```python
from sklearn.cluster import KMeans

from skllm import ClusterLabeler, Vectorizer
from skllm.datasets import get_classification_dataset

X, _ = get_classification_dataset()  # 30 movie reviews

embeddings = Vectorizer().fit_transform(X)
clusters = KMeans(n_clusters=3, random_state=0).fit_predict(embeddings)

labeler = ClusterLabeler(n_exemplars=8, random_state=0)
names = labeler.fit_transform(X, clusters)

labeler.names_  # {0: 'enthusiastic praise', 1: 'mixed verdicts', 2: 'harsh criticism'}
names[:2]       # array(['enthusiastic praise', 'enthusiastic praise'], dtype=object)
```

Any clusterer works, because the labeler only sees the ids. The example uses [embeddings](/docs/vectorization), but TF-IDF or any other features work the same way.

The cluster ids must be whole numbers, one per text. A list, a numpy array or a pandas `Series` all work, which covers what `fit_predict` returns. Floats, strings and booleans raise `TypeError`. You choose the model and supply credentials as for every other estimator. See [Models and providers](/docs/models-and-providers) and [Credentials and configuration](/docs/credentials-and-configuration).

## How a cluster gets its name

For each cluster, the labeler picks up to `n_exemplars` texts at random (10 by default). A smaller cluster shows all of its texts. Set `random_state` to pick the same texts on every run.

The prompt asks for a short topic name that tells this cluster apart from the others. The labeler keeps the answer as written, with surrounding spaces removed. To add your own vocabulary or naming rules, replace the prompt as described in [Customizing prompts](/docs/customizing-prompts). The template has one placeholder, `{texts}`.

More texts per cluster give the model more to go on, but make the prompt longer. The texts are picked at random, so a cluster that mixes several topics can get a name that fits only part of it.

{% callout title="Noise points" %}
DBSCAN and HDBSCAN give the id `-1` to points that belong to no cluster. The labeler never names `-1`. Those texts are not sent to the model, and `-1` always maps to `None`.
{% /callout %}

## Look up names

After `fit`, `names_` holds a plain dictionary from cluster id to name. You can edit a name by hand if it reads wrong.

`transform` takes cluster ids, not texts, and returns the name for each one. It sends no requests and needs no credentials. The names were all decided during `fit`. An id that was not seen during `fit` raises `ValueError`.

```python
labeler.transform([0, 1, -1])
# array(['enthusiastic praise', 'mixed verdicts', None], dtype=object)
```

Because `transform` takes cluster ids, `fit_transform(X, y)` returns the names for `y`, not a transform of the texts. For the same reason, the labeler cannot follow a clusterer as a normal step in a `Pipeline`.

## When naming fails

If any cluster fails to get a name, the whole `fit` fails. This covers a failed request and an empty answer. The `on_error` setting does not change this. A filled-in placeholder name would look like a real name in every later lookup, so the labeler refuses to keep one. After a failed `fit`, the labeler stays unfitted, and `transform` raises `NotFittedError`. See [Batch execution and error handling](/docs/batch-execution-and-error-handling) for how other estimators handle failures.

## Saving a fitted labeler

A saved labeler holds the names, and serving it only looks them up. Its bundle asks for no API key. See [Saving and loading](/docs/saving-and-loading).
