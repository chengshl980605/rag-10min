import unittest
from unittest.mock import patch

from config import EMBEDDING_DIM
from search_test import embed_query


class QueryEmbeddingTests(unittest.TestCase):

    def test_embed_query_delegates_to_llm_client(self):
        fake_vector = [0.1] * EMBEDDING_DIM

        with patch(
            "search_test.embed_text",
            return_value=fake_vector
        ) as mock_embed:

            result = embed_query("test query")

            mock_embed.assert_called_once_with(
                "test query",
                output_dimensionality=EMBEDDING_DIM
            )

            self.assertIs(result, fake_vector)