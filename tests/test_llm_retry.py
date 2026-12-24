from __future__ import annotations

import unittest
from unittest.mock import patch

import llm_client


class FakeAPIError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class CallWithRetryTests(unittest.TestCase):
    def test_retries_429_and_recovers(self) -> None:
        attempts = 0
        sleeps: list[float] = []

        def flaky_fn() -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise FakeAPIError("RESOURCE_EXHAUSTED: 429 Too Many Requests", status_code=429)
            return "ok"

        with patch("time.sleep", side_effect=sleeps.append) as mock_sleep:
            result = llm_client.call_with_retry(
                flaky_fn,
                max_retries=4,
                base_delay=0.8,
                max_delay=16.0,
                label="test_429",
            )

        self.assertEqual(result, "ok")
        self.assertEqual(attempts, 3)
        self.assertEqual(mock_sleep.call_count, 2)
        self.assertTrue(all(s > 0 for s in sleeps))

    def test_400_fails_immediately_without_retry(self) -> None:
        attempts = 0

        def bad_request_fn() -> str:
            nonlocal attempts
            attempts += 1
            raise FakeAPIError("INVALID_ARGUMENT: bad embedding config", status_code=400)

        with patch("time.sleep") as mock_sleep:
            with self.assertRaises(FakeAPIError) as ctx:
                llm_client.call_with_retry(
                    bad_request_fn,
                    max_retries=4,
                    label="test_400",
                )

        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(attempts, 1)
        mock_sleep.assert_not_called()

    def test_respects_max_retries_cap_on_persistent_429(self) -> None:
        attempts = 0
        sleeps: list[float] = []

        def always_429_fn() -> str:
            nonlocal attempts
            attempts += 1
            raise FakeAPIError("429 quota exceeded", status_code=429)

        max_retries = 3
        with patch("time.sleep", side_effect=sleeps.append) as mock_sleep:
            with self.assertRaises(FakeAPIError):
                llm_client.call_with_retry(
                    always_429_fn,
                    max_retries=max_retries,
                    base_delay=0.5,
                    max_delay=4.0,
                    label="test_cap",
                )

        # 首次尝试 + max_retries 次重试
        self.assertEqual(attempts, 1 + max_retries)
        self.assertEqual(len(sleeps), max_retries)

class GetClientTests(unittest.TestCase):

    def test_reuses_client(self):
        with patch.object(llm_client, "_client", None):
            with patch.object(
                llm_client.genai, "Client"
            ) as mock_client:
                first = llm_client.get_client()
                second = llm_client.get_client()

                self.assertIs(first, second)
                mock_client.assert_called_once()

if __name__ == "__main__":
    unittest.main(verbosity=2)