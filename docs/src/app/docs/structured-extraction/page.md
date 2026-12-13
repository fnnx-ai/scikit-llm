---
title: Structured extraction
---

`StructuredExtractor` reads each text and returns the fields that a schema describes. You get one record per text, as a list of dictionaries in input order.

```python
from skllm import StructuredExtractor

schema = {
    "type": "object",
    "properties": {
        "product": {"type": "string"},
        "rating": {"type": "integer"},
        "sentiment": {"type": "string", "enum": ["positive", "mixed", "negative"]},
        "complaint": {"type": ["string", "null"]},
    },
    "required": ["product", "rating", "sentiment", "complaint"],
    "additionalProperties": False,
}

reviews = [
    "The XR-200 headphones arrived with a scratched earcup. Sound is fine, but "
    "for 199 dollars I expected better. Two stars.",
    "The Aurora desk lamp has been perfect since day one. Assembly took five "
    "minutes and the dimmer is exactly what I wanted. Five stars.",
]

extractor = StructuredExtractor(schema=schema)
extractor.transform(reviews)
# [{'product': 'XR-200 headphones', 'rating': 2, 'sentiment': 'negative',
#   'complaint': 'arrived with a scratched earcup'},
#  {'product': 'Aurora desk lamp', 'rating': 5, 'sentiment': 'positive',
#   'complaint': None}]
```

The extractor learns nothing from data. You can call `transform` without calling `fit` first. Calling `fit` only checks the parameters.

## Describing the schema

The schema is either a JSON Schema dictionary or a pydantic model class.

```python
from pydantic import BaseModel

from skllm import StructuredExtractor


class Review(BaseModel):
    product: str
    rating: int
    complaint: str | None = None


extractor = StructuredExtractor(schema=Review)
```

scikit-llm does not depend on pydantic. When you save the extractor, the class is converted to its JSON Schema. A loaded extractor therefore needs neither your class nor pydantic. See [Saving and loading](/docs/saving-and-loading).

The top level of the schema must be an object, because each text gives one record. Any other schema raises `ValueError` on the first call. To get several records from one text, put them in an array under a property:

```python
schema = {
    "type": "object",
    "properties": {
        "people": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "role": {"type": "string"},
                },
                "required": ["name", "role"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["people"],
    "additionalProperties": False,
}
```

## Provider support

The schema goes to the provider with each request, through the provider's structured output mode. [Models and providers](/docs/models-and-providers) lists the mode for each provider. Each provider supports a different part of JSON Schema, so a schema that works with one provider can fail with another.

OpenAI's strict mode is used only when every object in the schema is closed. A closed object sets `additionalProperties` to `false` and lists every property in `required`. For a field that the text may not mention, keep it required and allow `null`, as `complaint` does above. A pydantic class does not produce a closed schema, so it is sent without strict mode.

The prompt contains only the text. The schema reaches the model through the provider's structured output mode, so a custom prompt template uses the single `{text}` placeholder. See [Customizing prompts](/docs/customizing-prompts).

## Failed samples

Every answer is checked against the schema before it is returned. A sample fails when its request fails, when the answer is not an object, or when the object does not fit the schema. A wrong field type, a missing required field, or an extra field in a closed object all count.

By default a failed sample becomes `None`, the batch shows one warning, and the reasons are kept in `errors_`. With `on_error="raise"`, the first failure stops the batch. See [Batch execution and error handling](/docs/batch-execution-and-error-handling).

```python
records = extractor.transform(reviews)
extractor.errors_
# (SampleError(index=1, error="BackendError: The model's answer does not fit the
#  extraction schema: Missing required property: sentiment in {'product':
#  'Aurora desk lamp', 'rating': 5, 'complaint': None}"),)
```
