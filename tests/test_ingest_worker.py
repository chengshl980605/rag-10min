import unittest
from unittest.mock import patch

from ingest_worker import AsyncIngestWorker, ChunkItem


class IngestWorkerTests(unittest.TestCase):

    def test_partial_batch_failure_can_be_retried(self):
        worker = AsyncIngestWorker(
            batch_size=2,
            database_url="postgresql://test",
        )

        batch1 = [
            ChunkItem(1, 0, "A"),
            ChunkItem(1, 1, "B"),
        ]
        batch2 = [
            ChunkItem(1, 2, "C"),
        ]

        with patch(
            "ingest_worker.embed_texts",
            side_effect=[
                RuntimeError("Initial failure"),
                RuntimeError("Initial failure"),
                [[0.1, 0.2], [0.3, 0.4]],
                RuntimeError("Retry failure"),
                [[0.5, 0.6]],
            ],
        ) as mock_embed, patch.object(
            worker, "_write_neon"
        ) as mock_write:

            worker._flush(batch1)
            worker._flush(batch2)

            self.assertEqual(worker.failed_count, 3)

            # First retry: partial embedding failure
            self.assertEqual(worker.retry_failed_rows(), 0)

            failed_rows = worker.get_failed_rows()

            self.assertEqual(len(failed_rows), 3)
            self.assertEqual(worker.failed_count, 3)
            self.assertEqual(worker.processed_count, 0)

            self.assertEqual(
                [row["embedding"] for row in failed_rows],
                [[0.1, 0.2], [0.3, 0.4], None],
            )

            mock_write.assert_not_called()
            mock_embed.reset_mock()

            # Second retry: only embed the missing chunk
            self.assertEqual(worker.retry_failed_rows(), 3)

            mock_embed.assert_called_once_with(["C"])

            self.assertEqual(worker.failed_count, 0)
            self.assertEqual(worker.processed_count, 3)
            self.assertEqual(worker.get_failed_rows(), [])

            mock_write.assert_called_once_with([
                (1, 0, "A", [0.1, 0.2]),
                (1, 1, "B", [0.3, 0.4]),
                (1, 2, "C", [0.5, 0.6]),
            ])

    def test_invalid_batch_size(self):
        for size in [-1, 0, 101]:
            with self.subTest(batch_size=size):
                with self.assertRaises(ValueError):
                    AsyncIngestWorker(
                        batch_size=size,
                        database_url="postgresql://test",
                    )

    def test_embedding_failure_can_be_retried(self):
        worker = AsyncIngestWorker(
            database_url="postgresql://test"
        )

        batch = [ChunkItem(1, 0, "hello")]

        with patch(
            "ingest_worker.embed_texts",
            side_effect=[
                RuntimeError("API unavailable"),
                [[0.1, 0.2]],
            ],
        ), patch.object(
            worker, "_write_neon"
        ) as mock_write:

            worker._flush(batch)

            self.assertEqual(worker.failed_count, 1)
            self.assertEqual(len(worker.get_failed_rows()), 1)
            self.assertIsNone(
                worker.get_failed_rows()[0]["embedding"]
            )

            mock_write.assert_not_called()

            retried_count = worker.retry_failed_rows()

            self.assertEqual(retried_count, 1)

            self.assertEqual(worker.failed_count, 0)
            self.assertEqual(worker.processed_count, 1)
            self.assertEqual(worker.get_failed_rows(), [])

            mock_write.assert_called_once_with(
                [(1, 0, "hello", [0.1, 0.2])]
            )