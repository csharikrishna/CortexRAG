from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from core.config import PROJECT_ROOT, get_retrieval_settings
from retrieval.engine import RetrievalEngine
from retrieval.evaluator import evaluate_engine, list_corpus_docs, load_cases, save_report


async def _main(eval_file: str | None, output_file: str | None) -> Path:
    settings = get_retrieval_settings()
    engine = RetrievalEngine(settings)
    await engine.startup()
    try:
        cases = load_cases(eval_file)
        report = await evaluate_engine(
            engine,
            cases,
            corpus_docs=list_corpus_docs(PROJECT_ROOT / "documents"),
        )
        target = Path(output_file) if output_file else PROJECT_ROOT / "reports" / "retrieval_eval_report.json"
        return save_report(report, target)
    finally:
        await engine.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retrieval evaluation over a saved query set.")
    parser.add_argument("--eval-file", dest="eval_file", default=None, help="Path to JSON evaluation cases.")
    parser.add_argument("--output-file", dest="output_file", default=None, help="Path to JSON report output.")
    args = parser.parse_args()
    report_path = asyncio.run(_main(args.eval_file, args.output_file))
    print(report_path)


if __name__ == "__main__":
    main()
