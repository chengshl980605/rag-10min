import unittest
from unittest.mock import Mock, patch

import llm_client


class GenerationTests(unittest.TestCase):

    def test_generate_answer_passes_temperature(self):
        fake_client = Mock()
        fake_client.models.generate_content.return_value.text = "Test answer"

        with patch(
            "llm_client.get_client",
            return_value=fake_client,
        ), patch.object(
            llm_client.chat_limiter,
            "acquire",
        ) as mock_acquire:

            result = llm_client.generate_answer(
                "Test prompt",
                temperature=0.2,
            )

            self.assertEqual(result, "Test answer")

            mock_acquire.assert_called_once_with(
                timeout=30.0
            )

            mock_generate = fake_client.models.generate_content
            mock_generate.assert_called_once()

            kwargs = mock_generate.call_args.kwargs

            self.assertEqual(kwargs["contents"], "Test prompt")
            self.assertAlmostEqual(
                kwargs["config"].temperature, 0.2
            )