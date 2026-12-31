import unittest
from unittest.mock import patch

from cli import main


class CLITests(unittest.TestCase):

    def test_ask_command(self):
        with patch(
            "rag_qa.ask_rag",
            return_value=("Test answer", [], {}),
        ) as mock_ask, patch(
            "builtins.print"
        ) as mock_print:

            main(["ask", "test question"])

            mock_ask.assert_called_once_with("test question")
            mock_print.assert_called_once_with("Test answer")