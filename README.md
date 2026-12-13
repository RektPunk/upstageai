<div style="text-align: center;">
  <img src="https://capsule-render.vercel.app/api?type=transparent&fontColor=0047AB&text=upstageai&height=120&fontSize=90"/>
</div>

An unofficial Python client for [Upstage AI](https://www.upstage.ai/ko), with sync and async APIs.

> [!CAUTION]
> Not affiliated with or endorsed by Upstage AI. Usage is subject to the [Upstage AI Terms of Service](https://www.upstage.ai/terms-of-service).

## Install

```bash
pip install upstageai
```

## Set your API key

The client reads `UPSTAGE_API_KEY` from the process environment. It does not load `.env` files itself.

```bash
# macOS / Linux
export UPSTAGE_API_KEY="your-api-key"

# Windows PowerShell
$env:UPSTAGE_API_KEY = "your-api-key"
```

## Responses

```python
import asyncio

from upstageai import AsyncUpstage, ResponsesRequest, Upstage

request = ResponsesRequest(input="Hi.")


def sync_examples():
    with Upstage() as client:
        # Synchronous create
        response = client.generate.create_response(request)
        print(response.output_text)

        # Synchronous streaming
        for event in client.generate.stream_response(request):
            if event.type == "response.output_text.delta":
                print(event.delta or "", end="")
        print()


async def async_examples():
    async with AsyncUpstage() as client:
        # Asynchronous create
        response = await client.generate.create_response(request)
        print(response.output_text)

        # Asynchronous streaming
        async for event in client.generate.stream_response(request):
            if event.type == "response.output_text.delta":
                print(event.delta or "", end="")
        print()


sync_examples()
asyncio.run(async_examples())
```

## Embeddings

```python
from upstageai import Upstage

with Upstage() as client:
    result = client.embed.embed(["hello", "world"])
    print(len(result.vectors), len(result.vectors[0]))
```

## Document Classification

```python
from upstageai import Upstage

with Upstage() as client:
    result = client.classify.classify(
        "invoice.png",
        ["invoice", "receipt"],
    )
    print(result.label)
```

## Information Extraction

```python
import json

from upstageai import Upstage

schema = {
    "type": "object",
    "properties": {"total": {"type": "number"}},
    "required": ["total"],
}

with Upstage() as client:
    result = client.extract.extract("invoice.png", schema)
    print(json.loads(result.content))
```

To process many documents in the background, use `create_async_job`, then poll
`retrieve_job(job_id, with_result=True)` and browse `list_jobs`.

## Document Parse

```python
from upstageai import Upstage

with Upstage() as client:
    result = client.parse.parse(
        "document.pdf",
        {"output_formats": ["markdown"]},
    )

    for element in result.elements:
        print(element.category, element.content.markdown)
```

Use `create_async_request` for large documents, then poll
`retrieve_async_request(request_id)` and download each batch with
`download_result(batch.download_url)`.

## File Search

```python
from upstageai import Upstage

with Upstage() as client:
    file = client.file_search.files.upload("handbook.pdf")
    store = client.file_search.vector_stores.create(name="handbook")
    client.file_search.vector_stores.files.create(store.id, file_id=file.id)

    # Indexing is asynchronous. Poll the file until its status is "completed".
    indexed = client.file_search.vector_stores.files.retrieve(store.id, file.id)
    print(indexed.status)

    results = client.file_search.search(store.id, query="refund policy")
    for result in results.data:
        print(result.filename, result.text)

    answer = client.file_search.create_response(
        input="How long do refunds take?",
        tools=[{"type": "file_search", "vector_store_ids": [store.id]}],
    )
    print(answer.output_text)
```

Every service is also available on `AsyncUpstage`; prefix calls with `await`
and use `async for` for streaming.
