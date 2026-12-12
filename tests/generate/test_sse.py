import asyncio

import pytest

from upstageai.generate.sse import SSEDecoder


def test_sse_decoder_handles_multiline_data_comments_and_fields():
    events = list(
        SSEDecoder().decode(
            [
                ": ping",
                "event: message",
                "id: chunk-1",
                'data: {"text":',
                'data: "two lines"}',
                "",
            ],
        ),
    )

    assert len(events) == 1
    assert events[0].data == '{"text":\n"two lines"}'
    assert events[0].event == "message"
    assert events[0].id == "chunk-1"


def test_sse_decoder_removes_one_optional_space_and_ignores_unknown_fields():
    events = list(SSEDecoder().decode(["unknown: ignored", "data:  value", ""]))

    assert events[0].data == " value"


def test_sse_decoder_strips_bom_only_from_the_first_line():
    events = list(
        SSEDecoder().decode(
            [
                "\ufeffdata: first",
                "",
                "data: \ufeffsecond",
                "",
            ],
        ),
    )

    assert [event.data for event in events] == ["first", "\ufeffsecond"]


def test_sse_decoder_ignores_comment_only_blocks():
    events = list(SSEDecoder().decode([": keep-alive", "", "data: value", ""]))

    assert len(events) == 1
    assert events[0].data == "value"
    assert events[0].event == "message"
    assert events[0].id is None


def test_sse_decoder_reuses_the_last_event_id():
    events = list(
        SSEDecoder().decode(
            [
                "id: chunk-7",
                "data: first",
                "",
                "data: second",
                "",
            ],
        ),
    )

    assert [event.id for event in events] == ["chunk-7", "chunk-7"]


def test_sse_decoder_discards_an_id_containing_a_null_character():
    events = list(
        SSEDecoder().decode(
            [
                "id: chunk-7",
                "data: first",
                "",
                "id: bad\x00id",
                "data: second",
                "",
            ],
        ),
    )

    assert [event.id for event in events] == ["chunk-7", "chunk-7"]


def test_sse_decoder_uses_message_for_an_empty_event_field():
    events = list(SSEDecoder().decode(["event:", "data: value", ""]))

    assert events[0].event == "message"


def test_sse_decoder_dispatches_a_pending_event_at_end_of_stream():
    events = list(SSEDecoder().decode(["data: final"]))

    assert len(events) == 1
    assert events[0].data == "final"


def test_sse_decoder_async_matches_sync_decoding():
    lines = ["event: message", "id: chunk-1", "data: first", "data: second", ""]

    async def async_lines():
        for line in lines:
            yield line

    async def collect():
        return [event async for event in SSEDecoder().decode_async(async_lines())]

    events = asyncio.run(collect())

    assert len(events) == 1
    assert events[0].data == "first\nsecond"
    assert events[0].event == "message"
    assert events[0].id == "chunk-1"


def test_sse_decoder_async_flushes_pending_event_at_end_of_stream():
    async def async_lines():
        yield "data: final"

    async def collect():
        return [event async for event in SSEDecoder().decode_async(async_lines())]

    events = asyncio.run(collect())

    assert [event.data for event in events] == ["final"]


@pytest.mark.parametrize("line", ["retry: 1000", "id", "data"])
def test_sse_decoder_accepts_lines_without_a_colon(line):
    events = list(SSEDecoder().decode([line, ""]))

    assert events == []
