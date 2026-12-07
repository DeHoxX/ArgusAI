"""EventBus abstraction with durable SQLite WAL implementation and InMemory test bus."""

from __future__ import annotations

import json
import sqlite3
import threading
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from argus_common.observability import get_logger, record_event_published

logger = get_logger("argus_common.bus")


class BusBackpressureError(RuntimeError):
    """Raised when unacked pending messages exceed max_pending backpressure threshold."""


@dataclass
class BusMessage:
    """Single message read from an EventBus stream."""

    msg_id: str
    topic: str
    key: str
    payload: dict[str, Any]


class EventBus(ABC):
    """Durable, swappable EventBus interface."""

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

    def pending_count(self, topic: str, group: str) -> int:
        """Return unconsumed/unacked message count for lag monitoring."""
        del topic, group
        return 0

    def seek_group(self, topic: str, group: str, seq: int = 0) -> None:
        """Reset consumer group offset for replay."""
        del topic, group, seq


class InMemoryEventBus(EventBus):
    """Thread-safe ephemeral EventBus for isolated unit tests."""

    def __init__(self, max_pending: int = 50000) -> None:
        self._lock = threading.Lock()
        self._streams: dict[str, deque[BusMessage]] = defaultdict(deque)
        self._offsets: dict[tuple[str, str], int] = defaultdict(int)
        self._seq = 0
        self.max_pending = max_pending

    def publish(self, topic: str, key: str, payload: dict[str, Any]) -> str:
        serialized = json.loads(json.dumps(payload, default=str))
        with self._lock:
            if len(self._streams[topic]) >= self.max_pending:
                raise BusBackpressureError(f"Topic {topic} reached max_pending={self.max_pending}")
            self._seq += 1
            msg_id = str(self._seq)
            self._streams[topic].append(
                BusMessage(msg_id=msg_id, topic=topic, key=key, payload=serialized)
            )
        record_event_published(topic)
        return msg_id

    def consume(
        self, topic: str, group: str, consumer: str, count: int = 50
    ) -> list[BusMessage]:
        del consumer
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

    def pending_count(self, topic: str, group: str) -> int:
        with self._lock:
            return max(0, len(self._streams[topic]) - self._offsets[(topic, group)])

    def seek_group(self, topic: str, group: str, seq: int = 0) -> None:
        with self._lock:
            self._offsets[(topic, group)] = max(0, seq)


class SQLiteEventBus(EventBus):
    """Durable SQLite WAL-backed event bus with consumer groups, offsets, replay, and backpressure."""

    def __init__(self, db_path: Path, max_pending: int = 50000) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.max_pending = max_pending
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS bus_messages (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    msg_key TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_bus_topic_seq ON bus_messages (topic, seq);

                CREATE TABLE IF NOT EXISTS bus_offsets (
                    topic TEXT NOT NULL,
                    group_name TEXT NOT NULL,
                    delivered_seq INTEGER NOT NULL DEFAULT 0,
                    acked_seq INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (topic, group_name)
                );
                """
            )

    def publish(self, topic: str, key: str, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, default=str)
        now = datetime.now(UTC).isoformat()
        with self._lock, self._conn:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM bus_messages m
                WHERE m.topic = ?
                  AND m.seq > COALESCE((SELECT MIN(acked_seq) FROM bus_offsets WHERE topic = ?), 0)
                """,
                (topic, topic),
            ).fetchone()
            if row and int(row["cnt"]) >= self.max_pending:
                raise BusBackpressureError(
                    f"Backpressure limit reached on {topic} (max_pending={self.max_pending})"
                )
            cur = self._conn.execute(
                "INSERT INTO bus_messages (topic, msg_key, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (topic, key, raw, now),
            )
            msg_id = str(cur.lastrowid)
        record_event_published(topic)
        return msg_id

    def consume(
        self, topic: str, group: str, consumer: str, count: int = 50
    ) -> list[BusMessage]:
        del consumer
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO bus_offsets (topic, group_name, delivered_seq, acked_seq) VALUES (?, ?, 0, 0)",
                (topic, group),
            )
            offset_row = self._conn.execute(
                "SELECT acked_seq FROM bus_offsets WHERE topic=? AND group_name=?",
                (topic, group),
            ).fetchone()
            last_seq = int(offset_row["acked_seq"]) if offset_row else 0
            rows = self._conn.execute(
                "SELECT seq, msg_key, payload_json FROM bus_messages WHERE topic=? AND seq > ? ORDER BY seq ASC LIMIT ?",
                (topic, last_seq, count),
            ).fetchall()
            if rows:
                max_seq = int(rows[-1]["seq"])
                self._conn.execute(
                    "UPDATE bus_offsets SET delivered_seq=? WHERE topic=? AND group_name=?",
                    (max_seq, topic, group),
                )
            return [
                BusMessage(
                    msg_id=str(r["seq"]),
                    topic=topic,
                    key=r["msg_key"],
                    payload=json.loads(r["payload_json"]),
                )
                for r in rows
            ]

    def ack(self, topic: str, group: str, msg_id: str) -> None:
        seq = int(msg_id)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO bus_offsets (topic, group_name, delivered_seq, acked_seq)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(topic, group_name) DO UPDATE SET
                    acked_seq = MAX(acked_seq, excluded.acked_seq),
                    delivered_seq = MAX(delivered_seq, excluded.delivered_seq)
                """,
                (topic, group, seq, seq),
            )

    def stream_length(self, topic: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM bus_messages WHERE topic=?", (topic,)
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def pending_count(self, topic: str, group: str) -> int:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM bus_messages m
                WHERE m.topic = ?
                  AND m.seq > COALESCE(
                      (SELECT acked_seq FROM bus_offsets WHERE topic=? AND group_name=?), 0
                  )
                """,
                (topic, topic, group),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def seek_group(self, topic: str, group: str, seq: int = 0) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO bus_offsets (topic, group_name, delivered_seq, acked_seq)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(topic, group_name) DO UPDATE SET
                    delivered_seq = excluded.delivered_seq,
                    acked_seq = excluded.acked_seq
                """,
                (topic, group, seq, seq),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
