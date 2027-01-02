import unittest
from unittest.mock import patch, call

from document_ingest import ingest_document
from ingest_worker import ChunkItem


class DocumentIngestTests(unittest.TestCase):

    @patch("document_ingest._update_document_status")
    @patch("document_ingest._create_document")
    @patch("document_ingest.AsyncIngestWorker")
    def test_retry_recovers_ingestion(
        self, mock_worker_cls, mock_create, mock_update
    ):
        worker = mock_worker_cls.return_value
        worker.database_url = "fake-db"
        worker.processed_count = 0
        worker.failed_count = 1
        worker.get_failed_rows.return_value = [
            {"retryable": True}
        ]
        mock_create.return_value = 42

        def recover():
            worker.processed_count = 1
            worker.failed_count = 0
            return 1

        worker.retry_failed_rows.side_effect = recover

        doc_id = ingest_document("Test", "test.txt", "abc")

        self.assertEqual(doc_id, 42)
        worker.retry_failed_rows.assert_called_once()
        mock_update.assert_called_once_with(
            "fake-db", 42, "ready"
        )

    @patch("document_ingest._update_document_status")
    @patch("document_ingest._create_document")
    @patch("document_ingest.AsyncIngestWorker")
    def test_successful_ingestion(
        self, mock_worker_cls, mock_create, mock_update
    ):
        worker = mock_worker_cls.return_value
        worker.database_url = "fake-db"
        worker.processed_count = 2
        worker.failed_count = 0
        mock_create.return_value = 42

        doc_id = ingest_document(
            title="Test",
            source="test.txt",
            content="abcdefgh",
            chunk_size=5,
            overlap=2,
        )

        self.assertEqual(doc_id, 42)

        mock_create.assert_called_once_with(
            "fake-db", "Test", "test.txt"
        )

        worker.start.assert_called_once()
        self.assertEqual(
            worker.submit.call_args_list,
            [
                call(ChunkItem(42, 0, "abcde")),
                call(ChunkItem(42, 1, "defgh")),
            ],
        )
        worker.stop.assert_called_once()

        mock_update.assert_called_once_with(
            "fake-db", 42, "ready"
        )

    @patch("document_ingest._update_document_status")
    @patch("document_ingest._create_document")
    @patch("document_ingest.AsyncIngestWorker")
    def test_failed_ingestion(
        self, mock_worker_cls, mock_create, mock_update
    ):
        worker = mock_worker_cls.return_value
        worker.database_url = "fake-db"
        worker.processed_count = 0
        worker.failed_count = 1
        mock_create.return_value = 42
        worker.get_failed_rows.return_value = [
            {"retryable": False}
        ]

        with self.assertRaises(RuntimeError):
            ingest_document("Test", "test.txt", "abc")

        worker.stop.assert_called_once()

        mock_update.assert_called_once_with(
            "fake-db", 42, "failed"
        )

        worker.retry_failed_rows.assert_not_called()

    @patch("document_ingest.AsyncIngestWorker")
    def test_empty_document(self, mock_worker_cls):
        with self.assertRaises(ValueError):
            ingest_document("Test", "test.txt", "   ")

        mock_worker_cls.assert_not_called()