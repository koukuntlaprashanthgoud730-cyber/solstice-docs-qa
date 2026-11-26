# STAND-IN DATA: replace before you submit

`docs.json` and `example_questions.json` in this folder are **stand-ins**.
They were written to match the shape of the Case Study 5 starter kit:
6 articles, a very short D-02, a long D-06, and 5 questions with Q-5 unanswerable.
They are **not** the official seed data.

Before you submit:

1. Copy the real `starter_kit/data/docs.json` and `starter_kit/data/example_questions.json`
   over the two files in this folder.
   The loader accepts the common shapes: `doc_id`/`id`, `title`, and `body`/`content`/`text`.
2. Edit `edge_cases.json` so its questions fit the real articles.
3. Run `python evaluate.py` and `pytest -v`. If a threshold or test fails, fix it.
4. Delete this file. While it exists, `evaluate.py` prints a warning.
