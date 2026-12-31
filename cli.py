import argparse


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="RAG-10min command line interface"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    ask_parser = subparsers.add_parser(
        "ask",
        help="Ask a question about indexed documents",
    )

    ask_parser.add_argument(
        "question",
        help="Question to ask",
    )

    args = parser.parse_args(argv)

    if args.command == "ask":
        question = args.question.strip()

        if not question:
            ask_parser.error("Question cannot be empty")

        from rag_qa import ask_rag

        answer, _, _ = ask_rag(question)
        print(answer)


if __name__ == "__main__":
    main()