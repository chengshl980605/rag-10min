from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any
from collections.abc import Sequence

from dotenv import dotenv_values
import psycopg

# 约定单一扣费点：embed_limiter.acquire() 在 llm_client.embed_texts() 内部完成，
# worker 层不再重复扣令牌。
from llm_client import embed_texts, is_transient_error
from config import EMBEDDING_MAX_BATCH_SIZE


def _get_database_url() -> str:
    env_url = os.environ.get("DATABASE_URL")
    if env_url:
        return env_url
    env_path = Path(__file__).resolve().parent / ".env"
    values = dotenv_values(env_path)
    db_url = values.get("DATABASE_URL")
    if not db_url:
        raise RuntimeError(f"DATABASE_URL not found in env or {env_path}")
    return db_url

def _is_retryable_failure(exc: Exception) -> bool:
    if isinstance(exc, ValueError):
        return False

    if isinstance(exc, psycopg.Error):
        if exc.sqlstate is not None:
            return exc.sqlstate in {
                "40001",  # Serialization failure
                "40P01",  # Deadlock detected
                "08006",  # Connection failure
                "57P01",  # Admin shutdown
            }

        return (
            isinstance(exc, psycopg.OperationalError)
            and is_transient_error(exc)
        )

    return is_transient_error(exc)


@dataclass
class ChunkItem:
    doc_id: int
    chunk_index: int
    content: str


class AsyncIngestWorker:
    def __init__(
        self,
        batch_size: int = 8,
        flush_interval: float = 1.0,
        queue_maxsize: int = 256,
        max_failed_rows: int = 1000,
        database_url: str | None = None,
    ) -> None:
        if not isinstance(batch_size, int) or not (
            1 <= batch_size <= EMBEDDING_MAX_BATCH_SIZE
        ):
            raise ValueError(
                f"batch_size must be an integer between "
                f"1 and {EMBEDDING_MAX_BATCH_SIZE}"
            )
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.max_failed_rows = max_failed_rows
        self.database_url = database_url or _get_database_url()

        self._queue: queue.Queue[ChunkItem | None] = queue.Queue(maxsize=queue_maxsize)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._stats_lock = threading.Lock()
        self.processed_count = 0
        self.failed_count = 0
        self.dropped_dlq_count = 0

        self._dlq_lock = threading.Lock()
        self._failed_rows: deque[dict[str, Any]] = deque(maxlen=max_failed_rows)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="ingest-worker", daemon=False)
        self._thread.start()

    def submit(self, item: ChunkItem, timeout: float | None = None) -> None:
        if self._stop_event.is_set():
            raise RuntimeError("AsyncIngestWorker is stopping or stopped")
        self._queue.put(item, timeout=timeout)

    def stop(self, join_timeout: float | None = 30.0) -> None:
        if self._thread is None:
            return
        self._stop_event.set()
        # 哨兵值唤醒阻塞中的 worker；若队列满则等腾出槽位
        self._queue.put(None)
        self._queue.join()
        self._thread.join(timeout=join_timeout)
        self._thread = None

    def _run(self) -> None:
        batch: list[ChunkItem] = []
        last_flush = time.monotonic()

        while True:
            remaining = self.flush_interval - (time.monotonic() - last_flush)
            item: ChunkItem | None = None
            got_item = False
            should_exit = False

            try:
                if remaining > 0:
                    item = self._queue.get(timeout=remaining)
                else:
                    item = self._queue.get_nowait()
                got_item = True
            except queue.Empty:
                got_item = False

            try:
                if got_item:
                    if item is None:
                        should_exit = True
                    else:
                        batch.append(item)

                now = time.monotonic()
                time_due = (now - last_flush) >= self.flush_interval
                batch_full = len(batch) >= self.batch_size

                if batch and (batch_full or time_due or should_exit):
                    self._flush(batch)
                    batch.clear()
                    last_flush = time.monotonic()

                if should_exit:
                    break
            finally:
                if got_item:
                    self._queue.task_done()

    def _embed_batch(self, batch: list[ChunkItem]) -> list[tuple[int, int, str, list[float]]]:
        vectors = embed_texts(
            [item.content for item in batch]
        )
        
        return [
            (item.doc_id, item.chunk_index, item.content, vec)
            for item, vec in zip(batch, vectors, strict=True)
        ]

    def _dedup_rows(
        self, rows: list[tuple[int, int, str, list[float]]]
    ) -> list[tuple[int, int, str, list[float]]]:
        deduped: dict[tuple[int, int], tuple[int, int, str, list[float]]] = {}
        for row in rows:
            deduped[(row[0], row[1])] = row
        return list(deduped.values())

    def _write_neon(self, rows: list[tuple[int, int, str, list[float]]]) -> None:
        payload = self._dedup_rows(rows)
        if not payload:
            return
        sql = """
        INSERT INTO chunks (document_id, chunk_index, content, embedding)
        VALUES (%s, %s, %s, %s::vector)
        ON CONFLICT (document_id, chunk_index) DO UPDATE
        SET content = EXCLUDED.content,
            embedding = EXCLUDED.embedding
        """
        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.executemany(sql, payload)
            conn.commit()

    def _record_failed_rows(
        self,
        rows: Sequence[
            tuple[int, int, str, list[float] | None]
        ],
        err: Exception,
        *,
        increment_failed_count: bool = True,
    ) -> None:
        now = time.time()
        err_str = f"{type(err).__name__}: {err}"
        retryable = _is_retryable_failure(err)
        with self._dlq_lock:
            for doc_id, chunk_index, content, vec in rows:
                if len(self._failed_rows) == self._failed_rows.maxlen:
                    self.dropped_dlq_count += 1
                self._failed_rows.append(
                    {
                        "document_id": doc_id,
                        "chunk_index": chunk_index,
                        "content": content,
                        "embedding": vec,
                        "error": err_str,
                        "failed_at": now,
                        "retryable": retryable,
                    }
                )
        if increment_failed_count:
            with self._stats_lock:
                self.failed_count += len(rows)

    def _flush(self, batch: list[ChunkItem]) -> None:
        if not batch:
            return

        rows: list[tuple[int, int, str, list[float]]] = []
        try:
            rows = self._embed_batch(batch)
            self._write_neon(rows)
        except Exception as exc:
            print(
                f"[ingest_worker] flush failed ({len(batch)} items): {exc}"
            )

            if rows:
                self._record_failed_rows(rows, exc)
            else:
                failed_rows = [
                    (
                        item.doc_id,
                        item.chunk_index,
                        item.content,
                        None,
                    )
                    for item in batch
                ]

                self._record_failed_rows(failed_rows, exc)

            return

        with self._stats_lock:
            self.processed_count += len(rows)

    def get_failed_rows(self) -> list[dict[str, Any]]:
        with self._dlq_lock:
            return list(self._failed_rows)

    def retry_failed_rows(self) -> int:
        with self._dlq_lock:
            pending = list(self._failed_rows)
            self._failed_rows.clear()

        if not pending:
            return 0

        rows = [
            (r["document_id"], r["chunk_index"], r["content"], r["embedding"])
            for r in pending
        ]
        try:
            missing_indices = [
                i for i, row in enumerate(rows)
                if row[3] is None
            ]

            retry_batch_size = self.batch_size

            for start in range(0, len(missing_indices), retry_batch_size):
                indices = missing_indices[start:start + retry_batch_size]

                batch = [
                    ChunkItem(
                        doc_id=rows[i][0],
                        chunk_index=rows[i][1],
                        content=rows[i][2],
                    )
                    for i in indices
                ]

                embedded_rows = self._embed_batch(batch)

                for i, row in zip(indices, embedded_rows, strict=True):
                    rows[i] = row

            self._write_neon(rows)
        except Exception as exc:
            print(f"[ingest_worker] retry failed ({len(rows)} rows): {exc}")
            self._record_failed_rows(
                rows,
                exc,
                increment_failed_count=False,
            )
            return 0

        with self._stats_lock:
            self.failed_count = max(0, self.failed_count - len(rows))
            self.processed_count += len(rows)
        return len(rows)

    def dump_failed_rows(self, path: str | Path) -> int:
        rows = self.get_failed_rows()
        out_path = Path(path)
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return len(rows)


if __name__ == "__main__":
    worker = AsyncIngestWorker(batch_size=4, flush_interval=1.0, queue_maxsize=64)
    worker.start()

    sample_chunks = [
        ChunkItem(1, 2, "打奶泡温度建议控制在 55-65 摄氏度，超过 70 摄氏度容易烫伤牛奶。"),
        ChunkItem(1, 3, "卡布奇诺奶泡更厚重，拿铁奶泡更薄且更适合拉花。"),
    ]
    for chunk in sample_chunks:
        worker.submit(chunk)

    worker.stop()
    print(
        f"done: processed={worker.processed_count}, "
        f"failed={worker.failed_count}, dlq={len(worker.get_failed_rows())}"
    )