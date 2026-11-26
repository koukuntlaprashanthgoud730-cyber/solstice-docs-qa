#!/usr/bin/env python3
"""Standalone evaluation: runs the 5 example questions + 5 edge cases against the engine.

    python evaluate.py              # extractive mode
    python evaluate.py --use-llm    # grounded LLM synthesis (needs OPENAI_API_KEY)
    python evaluate.py -v           # also print each answer

Exit code 0 only if every case routes to the expected doc (or abstains when expected).
No web server, database or third-party package required.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from backend.config import get_settings  # noqa: E402
from backend.retrieval import DocsQAEngine  # noqa: E402
from backend.seed import load_docs, load_questions  # noqa: E402

# Expected routing from the case-study plan, used only if example_questions.json has no expected field.
PLAN_EXPECTED = {"Q-1": "D-01", "Q-2": "D-01", "Q-3": "D-03", "Q-4": "D-06", "Q-5": None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--use-llm", action="store_true", help="use grounded LLM synthesis if OPENAI_API_KEY is set")
    ap.add_argument("-v", "--verbose", action="store_true", help="print the answer text for each case")
    args = ap.parse_args()

    s = get_settings()
    docs = load_docs(s.docs_path)
    engine = DocsQAEngine(docs, s.min_bm25_score, s.min_query_coverage)

    cases = []
    for q in load_questions(s.examples_path):
        exp = q["expected_doc_id"] if q["has_expected"] else PLAN_EXPECTED.get(q["id"], "UNKNOWN")
        cases.append(("example", q["id"], q["question"], exp))
    edge_path = ROOT / "data" / "edge_cases.json"
    if edge_path.exists():
        for q in load_questions(edge_path):
            cases.append(("edge", q["id"], q["question"], q["expected_doc_id"]))

    if (ROOT / "data" / "STAND_IN_DATA.md").exists():
        print("WARNING: data/STAND_IN_DATA.md exists. You are evaluating STAND-IN seed data, "
              "not the official starter kit.\n")
    if args.use_llm and not s.llm_available:
        print("NOTE: --use-llm requested but OPENAI_API_KEY is not set -> extractive mode.\n")

    print(f"Corpus: {len(docs)} docs -> {len(engine.chunks)} chunks | gate: BM25 >= {s.min_bm25_score} "
          f"AND coverage >= {s.min_query_coverage:.0%}\n")
    header = f"{'':4} {'ID':5} {'TYPE':8} {'EXPECTED':9} {'GOT':9} {'BM25':>6} {'COV':>5}  QUESTION"
    print(header)
    print("-" * len(header))

    passed = 0
    for kind, qid, question, expected in cases:
        r = engine.answer(question, use_llm=args.use_llm, api_key=s.openai_api_key, model=s.openai_model,
                          base_url=s.openai_base_url)
        ok = expected != "UNKNOWN" and r.source_doc_id == expected
        passed += ok
        exp_s = expected or "ABSTAIN"
        got_s = r.source_doc_id or "ABSTAIN"
        print(f"{'PASS' if ok else 'FAIL':4} {qid:5} {kind:8} {exp_s:9} {got_s:9} {r.confidence:6.2f} "
              f"{r.coverage:5.0%}  {question}")
        if args.verbose or not ok:
            print(f"{'':11}-> [{r.mode}] {r.answer}")
            if r.abstain_reason:
                print(f"{'':11}   reason: {r.abstain_reason}")

    total = len(cases)
    print("-" * len(header))
    print(f"{passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
