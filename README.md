# upstageai

An unofficial Python client for [Upstage AI](https://www.upstage.ai/ko), with sync and async APIs.

> [!CAUTION]
> Not affiliated with or endorsed by Upstage AI. Usage is subject to the [Upstage AI Terms of Service](https://www.upstage.ai/terms-of-service).

```bash
export UPSTAGE_API_KEY="up_..."
```

## Responses API

```python
from upstageai import Upstage

with Upstage() as client:
    response = client.create_response(
        {"input": "Explain vector search in one sentence.", "max_output_tokens": 128},
    )
    print(response.output_text)

    for event in client.stream_response({"input": "Count from 1 to 5."}):
        if event.type == "response.output_text.delta":
            print(event.delta or "", end="")
```

Payloads can be dicts or `ResponsesRequest`:

```python
from upstageai import ResponsesRequest

response = client.create_response(
    ResponsesRequest(input="Summarize this document.", reasoning={"effort": "low"}),
)
```

### Async

```python
import asyncio

from upstageai import AsyncUpstage


async def main() -> None:
    async with AsyncUpstage() as client:
        response = await client.create_response({"input": "Hello"})
        print(response.output_text)

        async for event in client.stream_response({"input": "Count from 1 to 5."}):
            if event.type == "response.output_text.delta":
                print(event.delta or "", end="")


asyncio.run(main())
```

### Tools and structured outputs

```python
response = client.create_response(
    {
        "input": "How long do refunds take?",
        "tools": [
            {
                "type": "file_search",
                "vector_store_ids": ["vs_abc123"],
                "max_num_results": 5,
            },
        ],
    },
)

response = client.create_response(
    {
        "input": "Classify this ticket: my card was declined.",
        "text": {
            "format": {
                "type": "json_schema",
                "name": "ticket",
                "schema": {
                    "type": "object",
                    "properties": {
                        "category": {
                            "type": "string",
                            "enum": ["billing", "technical", "account"],
                        },
                    },
                    "required": ["category"],
                },
            },
        },
    },
)
```

## Information Extraction

```python
from upstageai import Upstage

with Upstage() as client:
    result = client.extract.extract(
        "invoice.png",
        {
            "type": "object",
            "properties": {"total": {"type": "number"}},
            "required": ["total"],
        },
    )
    print(result.content)
```

## Document Parse

```python
from upstageai import Upstage

with Upstage() as client:
    result = client.parse.parse(
        "document.pdf",
        {"output_formats": ["markdown"]},
    )

    for element in result.elements:
        print(element.category, element.content)
```
