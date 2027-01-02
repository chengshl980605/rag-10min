import psycopg

from chunking import chunk_text
from ingest_worker import AsyncIngestWorker, ChunkItem


def _create_document(
    database_url: str,
    title: str,
    source: str,
) -> int:
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (title, source, status)
                VALUES (%s, %s, 'processing')
                RETURNING id;
                """,
                (title, source),
            )
            doc_id = cur.fetchone()[0]

    return doc_id


def _update_document_status(
    database_url: str,
    doc_id: int,
    status: str,
) -> None:
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE documents
                SET status = %s
                WHERE id = %s;
                """,
                (status, doc_id),
            )


def ingest_document(
    title: str,
    source: str,
    content: str,
    chunk_size: int = 120,
    overlap: int = 20,
    database_url: str | None = None,
) -> int:
    chunks = chunk_text(content, chunk_size, overlap)

    if not chunks:
        raise ValueError("Document content cannot be empty")

    worker = AsyncIngestWorker(database_url=database_url)
    db_url = worker.database_url

    doc_id = _create_document(db_url, title, source)

    try:
        worker.start()

        try:
            for idx, chunk in enumerate(chunks):
                worker.submit(
                    ChunkItem(
                        doc_id=doc_id,
                        chunk_index=idx,
                        content=chunk,
                    )
                )
        finally:
            worker.stop()
        
        if worker.failed_count > 0:
            failed_rows = worker.get_failed_rows()

            if (
                failed_rows
                and len(failed_rows) == worker.failed_count
                and all(row["retryable"] for row in failed_rows)
            ):
                worker.retry_failed_rows()

        if (
            worker.failed_count > 0
            or worker.processed_count != len(chunks)
        ):
            raise RuntimeError(
                f"Document {doc_id} ingestion incomplete: "
                f"processed={worker.processed_count}, "
                f"failed={worker.failed_count}"
            )

        _update_document_status(db_url, doc_id, "ready")

    except Exception:
        _update_document_status(db_url, doc_id, "failed")
        raise

    return doc_id