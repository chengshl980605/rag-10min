import unittest
from unittest.mock import Mock, patch

import llm_client


class BatchEmbeddingTests(unittest.TestCase):

    def test_oversized_batch_is_rejected(self):
        with patch("llm_client.get_client") as mock_client:
            with self.assertRaises(ValueError):
                llm_client.embed_texts(["hello"] * 101)

            mock_client.assert_not_called()

    def test_embed_texts_batch(self):
        fake_client = Mock()

        fake_client.models.embed_content.return_value.embeddings = [
            Mock(values=[0.1, 0.2]),
            Mock(values=[0.3, 0.4]),
        ]

        with patch(
            "llm_client.get_client",
            return_value=fake_client,
        ), patch.object(
            llm_client.embed_limiter,
            "acquire",
        ) as mock_acquire:

            result = llm_client.embed_texts(
                ["hello", "world"]
            )

        self.assertEqual(
            result,
            [[0.1, 0.2], [0.3, 0.4]],
        )

        mock_acquire.assert_called_once_with(timeout=30.0)

        fake_client.models.embed_content.assert_called_once()

        kwargs = fake_client.models.embed_content.call_args.kwargs

        self.assertEqual(
            kwargs["contents"],
            ["hello", "world"],
        )