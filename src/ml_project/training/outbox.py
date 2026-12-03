"""Transactional outbox publisher and queue consumer for training jobs.

The publisher durably records queue publication so a training job is never lost
between database insertion and queue publication. Two implementations are
provided:

* ``VercelOutboxPublisher`` / ``VercelQueueConsumer`` use the Vercel Queues
  Python SDK (``vercel-queue``) and are used on Vercel, where the worker runs
  as a Vercel Daemon. These follow the published SDK contract but cannot be
  exercised without a Vercel deployment, so they are unverified locally.
* ``LocalOutboxPublisher`` / ``LocalQueueConsumer`` use an in-process message
  bus. This is *only* a test/local message bus -- training job state always
  lives in PostgreSQL, never in the bus. It lets the API and worker be tested
  without a Vercel deployment.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from ml_project.config import get_environment

#: In-process message bus for local / test mode. Job state is never stored here;
#: this bus only carries queue messages while Vercel Queues is unavailable.
_local_bus: deque[dict[str, Any]] = deque()


@dataclass
class QueuedMessage:
    """One dequeued message with an explicit acknowledgement lifecycle."""

    message_id: str
    topic: str
    payload: dict[str, Any]
    idempotency_key: str | None = None
    delivery_count: int = 1
    _consumer: QueueConsumer | None = field(default=None, repr=False)

    def acknowledge(self) -> None:
        if self._consumer is not None:
            self._consumer.acknowledge(self.message_id)


class OutboxPublisher(ABC):
    """Publish one outbox payload to the training topic."""

    @abstractmethod
    def publish(
        self,
        *,
        topic: str,
        payload: dict[str, Any],
        idempotency_key: str | None = None,
    ) -> str | None:
        """Publish ``payload`` to ``topic`` and return the queue message id."""


class QueueConsumer(ABC):
    """Consume training-job messages from the queue."""

    @abstractmethod
    def poll(self, *, limit: int = 1) -> list[QueuedMessage]:
        """Poll up to ``limit`` messages from the training topic."""

    @abstractmethod
    def acknowledge(self, message_id: str) -> None:
        """Acknowledge one message after its result is durably recorded."""


class LocalOutboxPublisher(OutboxPublisher):
    """In-process publisher for local development and tests."""

    def publish(
        self,
        *,
        topic: str,
        payload: dict[str, Any],
        idempotency_key: str | None = None,
    ) -> str | None:
        message_id = str(uuid4())
        _local_bus.append(
            {
                "message_id": message_id,
                "topic": topic,
                "payload": payload,
                "idempotency_key": idempotency_key,
                "delivery_count": 1,
            }
        )
        return message_id


class LocalQueueConsumer(QueueConsumer):
    """In-process consumer for local development and tests."""

    def poll(self, *, limit: int = 1) -> list[QueuedMessage]:
        messages: list[QueuedMessage] = []
        for _ in range(min(limit, len(_local_bus))):
            raw = _local_bus.popleft()
            messages.append(
                QueuedMessage(
                    message_id=raw["message_id"],
                    topic=raw["topic"],
                    payload=raw["payload"],
                    idempotency_key=raw.get("idempotency_key"),
                    delivery_count=raw.get("delivery_count", 1),
                    _consumer=self,
                )
            )
        return messages

    def acknowledge(self, message_id: str) -> None:
        # Local bus removes a message when it is polled, so acknowledgement is
        # a no-op here. Kept for interface symmetry with the Vercel consumer.
        return None


class VercelOutboxPublisher(OutboxPublisher):
    """Publish training-job messages to Vercel Queues via the Python SDK."""

    def __init__(self, topic: str = "training-jobs") -> None:
        self.topic = topic
        self._client = None

    def _get_client(self):
        if self._client is None:
            from vercel.queue.sync import QueueClient

            self._client = QueueClient()
        return self._client

    def publish(
        self,
        *,
        topic: str | None = None,
        payload: dict[str, Any],
        idempotency_key: str | None = None,
    ) -> str | None:
        client = self._get_client()
        topic = topic or self.topic
        message_id = client.send(
            topic,
            payload,
            idempotency_key=(
                str(idempotency_key) if idempotency_key is not None else None
            ),
        )
        return str(message_id) if message_id is not None else None


class VercelQueueConsumer(QueueConsumer):
    """Consume training-job messages from Vercel Queues (manual-lifecycle mode).

    Verified against the installed ``vercel.queue.sync`` SDK
    (``QueueClient.poll`` -> ``Iterator[Delivery]``):

    * ``Delivery.accept()`` returns the ``Message`` and detaches the delivery
      from the SDK's automatic context-manager lifecycle. The default SDK
      lifecycle acknowledges a message on a *clean* ``with`` exit and leaves it
      unacknowledged on an exception, which is the opposite of what this worker
      needs (it must acknowledge a terminal *failure* and leave a *successful*
      retry-eligible attempt* unacknowledged so the queue redelivers it).
    * ``client.acknowledge(message)`` / ``client.extend_lease(message, ...)``
      take the ``Message`` (or its ``MessageMetadata``), not a bare id.

    Because the acknowledgement decision is made after training, and training
    can outlive the SDK delivery context, the consumer takes manual ownership.
    """

    def __init__(
        self,
        topic: str = "training-jobs",
        consumer_group: str = "ml-training-worker",
        lease_duration: float = 300.0,
    ) -> None:
        self.topic = topic
        self.consumer_group = consumer_group
        self.lease_duration = lease_duration
        self._client = None
        #: message_id -> message awaiting acknowledgement (manual lifecycle).
        self._pending: dict[str, Any] = {}

    def _get_client(self):
        if self._client is None:
            from vercel.queue.sync import QueueClient

            self._client = QueueClient()
        return self._client

    def poll(self, *, limit: int = 1) -> list[QueuedMessage]:
        client = self._get_client()
        messages: list[QueuedMessage] = []
        for delivery in client.poll(
            self.topic,
            self.consumer_group,
            limit=limit,
            lease_duration=self.lease_duration,
        ):
            message = delivery.accept()  # take manual ownership of lease/ack
            self._pending[message.message_id] = message
            metadata = message.metadata
            messages.append(
                QueuedMessage(
                    message_id=message.message_id,
                    topic=metadata.topic,
                    payload=message.payload,
                    idempotency_key=None,
                    # delivery_count is the queue-level redelivery count; the
                    # worker's retry accounting lives on the training job row,
                    # not on the queue message.
                    delivery_count=metadata.delivery_count,
                    _consumer=self,
                )
            )
        return messages

    def extend_lease(self, message_id: str, *, seconds: float) -> None:
        """Renew the queue visibility lease for an in-flight message."""
        message = self._pending.get(message_id)
        if message is not None:
            self._get_client().extend_lease(message, duration=seconds)

    def acknowledge(self, message_id: str) -> None:
        message = self._pending.pop(message_id, None)
        if message is None:
            return  # already acknowledged or unknown idempotent redelivery
        self._get_client().acknowledge(message)


def get_outbox_publisher() -> OutboxPublisher:
    """Return the publisher configured for the current environment.

    Vercel Queues is used when running on Vercel (``VERCEL`` environment
    variable set). Everywhere else a local in-process bus is used so the API
    and worker can be exercised locally and in tests without a deployment.
    """
    if get_environment() == "production" or os.getenv("VERCEL"):
        return VercelOutboxPublisher()
    return LocalOutboxPublisher()


def get_queue_consumer() -> QueueConsumer:
    """Return the queue consumer configured for the current environment."""
    if get_environment() == "production" or os.getenv("VERCEL"):
        return VercelQueueConsumer()
    return LocalQueueConsumer()


def reset_local_bus() -> None:
    """Clear the in-process bus (tests only)."""
    _local_bus.clear()


def local_bus_messages() -> list[dict[str, Any]]:
    """Return a snapshot of the in-process bus (tests only)."""
    return list(_local_bus)
