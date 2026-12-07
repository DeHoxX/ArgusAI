"""EventBus abstraction with Redis Streams and InMemory implementations."""

from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

from argus_common.observability import get_logger, record_event_published

logger = get_logger("argus_common.bus")


@dataclass
class BusMessage:
    """Single message read from an EventBus stream."""

    msg_id: str
    topic: str
    key: str
    payload: dict[str, Any]


class EventBus(ABC):
    """Kafka-swappable EventBus interface."""

    @abstractmethod
    def publish(self, topic: str, key: str, payload: dict[str, Any]) -> str:
        """Publish a JSON-serializable payload and return message ID."""

    @abstractmethod
    def consume(
        self, topic: str, group: str, consumer: str, count: int = 50
    ) -> list[BusMessage]:
        """Read pending/new messages for a consumer group."""

    @abstractmethod
    def ack(self, topic: str, group: str, msg_id: str) -> None:
        """Acknowledge processing of a message."""

    @abstractmethod
    def stream_length(self, topic: str) -> int:
        """Return total messages currently recorded in the topic."""


class InMemoryEventBus(EventBus):
    """Thread-safe local EventBus simulating Redis Streams consumer groups."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._streams: dict[str, deque[BusMessage]] = defaultdict(deque)
        self._offsets: dict[tuple[str, str], int] = defaultdict(int)
        self._seq = 0

    def publish(self, topic: str, key: str, payload: dict[str, Any]) -> str:
        serialized = json.loads(json.dumps(payload, default=str))
        with self._lock:
            self._seq += 1
            msg_id = f"{self._seq}-0"
            self._streams[topic].append(
                BusMessage(msg_id=msg_id, topic=topic, key=key, payload=serialized)
            )
        record_event_published(topic)
        return msg_id

    def consume(
        self, topic: str, group: str, consumer: str, count: int = 50
    ) -> list[BusMessage]:
        del consumer  # single-consumer group offset in local mode
        with self._lock:
            items = list(self._streams[topic])
            start = self._offsets[(topic, group)]
            batch = items[start : start + count]
            self._offsets[(topic, group)] = start + len(batch)
            return batch

    def ack(self, topic: str, group: str, msg_id: str) -> None:
        del topic, group, msg_id

    def stream_length(self, topic: str) -> int:
        with self._lock:
            return len(self._streams[topic])


class RedisStreamsEventBus(EventBus):
    """Production EventBus backed by Redis 7 Streams (`XADD` / `XREADGROUP`)."""

    def __init__(self, redis_url: str) -> None:
        import redis

        self._client = redis.Redis.from_url(redis_url, decode_responses=True)
        self._ensured_groups: set[tuple[str, str]] = set()

    def _ensure_group(self, topic: str, group: str) -> None:
        if (topic, group) in self._ensured_groups:
            return
        try:
            self._client.xgroup_create(topic, group, id="0", mkstream=True)
        except Exception as exc:
            if "BUSYGROUP" not in str(exc):
                raise
        self._ensured_groups.add((topic, group))

    def publish(self, topic: str, key: str, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, default=str)
        msg_id = str(self._client.xadd(topic, {"key": key, "payload": raw}))
        record_event_published(topic)
        return msg_id

    def consume(
        self, topic: str, group: str, consumer: str, count: int = 50
    ) -> list[BusMessage]:
        self._ensure_group(topic, group)
        resp = self._client.xreadgroup(group, consumer, {topic: ">"}, count=count, block=50)
        messages: list[BusMessage] = []
        for _stream_name, entries in resp:
            for msg_id, fields in entries:
                payload = json.loads(fields["payload"])
                messages.append(
                    BusMessage(
                        msg_id=str(msg_id),
                        topic=topic,
                        key=fields.get("key", ""),
                        payload=payload,
                    )
                )
        return messages

    def ack(self, topic: str, group: str, msg_id: str) -> None:
        self._client.xack(topic, group, msg_id)

    def stream_length(self, topic: str) -> int:
        return int(self._client.xlen(topic))
