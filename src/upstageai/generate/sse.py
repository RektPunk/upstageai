from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ServerSentEvent:
    """One dispatched SSE event."""

    data: str
    event: str = "message"
    id: str | None = None


class SSEDecoder:
    """Turn SSE lines into events, preserving the protocol's field semantics."""

    def __init__(self) -> None:
        self._data_lines: list[str] = []
        self._event_type = ""
        self._last_event_id: str | None = None
        self._is_first_line = True

    def feed(self, line: str) -> ServerSentEvent | None:
        """Consume one line (without its line ending), returning a dispatched event."""
        if self._is_first_line:
            line = line.removeprefix("\ufeff")
            self._is_first_line = False

        if line == "":
            return self._dispatch()

        if line.startswith(":"):
            return None

        field, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]

        if field == "data":
            self._data_lines.append(value)
        elif field == "event":
            self._event_type = value
        elif field == "id" and "\x00" not in value:
            self._last_event_id = value

        return None

    def flush(self) -> ServerSentEvent | None:
        """Dispatch a final event when the stream ends without a blank line."""
        return self._dispatch()

    def _dispatch(self) -> ServerSentEvent | None:
        if not self._data_lines:
            self._event_type = ""
            return None

        data = "\n".join(self._data_lines)
        self._data_lines.clear()
        event_type = self._event_type or "message"
        self._event_type = ""

        if not data:
            return None

        return ServerSentEvent(
            data=data,
            event=event_type,
            id=self._last_event_id,
        )

    def decode(self, lines: Iterable[str]) -> Iterator[ServerSentEvent]:
        """Decode an iterable of lines. Events dispatch at blank lines."""
        for line in lines:
            event = self.feed(line)
            if event is not None:
                yield event

        final_event = self.flush()
        if final_event is not None:
            yield final_event

    async def decode_async(
        self,
        lines: AsyncIterable[str],
    ) -> AsyncIterator[ServerSentEvent]:
        """Decode an asynchronous iterable of lines without buffering the stream."""
        async for line in lines:
            event = self.feed(line)
            if event is not None:
                yield event

        final_event = self.flush()
        if final_event is not None:
            yield final_event
