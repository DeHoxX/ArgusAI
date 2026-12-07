"""Consumes EventBus topics and persists EventV1 into StateStore."""

from __future__ import annotations

from argus_common.bus import EventBus
from argus_common.schemas import EventV1
from argus_common.storage import StateStore


class EventStoreWriter:
    """Consumer group cg-event-store persisting raw and enriched events."""

    TOPICS = ("argus.events.raw", "argus.events.enriched")
    GROUP = "cg-event-store"

    def __init__(self, bus: EventBus, store: StateStore) -> None:
        self.bus = bus
        self.store = store

    def drain_once(self, max_per_topic: int = 200) -> int:
        written = 0
        for topic in self.TOPICS:
            msgs = self.bus.consume(topic, self.GROUP, "writer-1", count=max_per_topic)
            for msg in msgs:
                event = EventV1.model_validate(msg.payload)
                self.store.insert_event(event)
                self.bus.ack(topic, self.GROUP, msg.msg_id)
                written += 1
        return written
