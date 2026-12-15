import random

from common.icl_tasks import END_OF_TEXT, TASKS, make_corpus, make_prompt


def test_tasks():
    assert TASKS["reverse"]("abc") == "cba"
    assert TASKS["sort"]("cab") == "abc"
    assert TASKS["shift"]("abz") == "bca"
    assert TASKS["double"]("ab") == "aabb"
    assert TASKS["first_last"]("hello") == "ho"


def test_prompt_has_k_examples_and_open_query():
    prompt, answer = make_prompt(random.Random(0), "reverse", 3)
    lines = prompt.replace(END_OF_TEXT, "").split("\n")
    assert len(lines) == 4                     # 3 solved examples + the query
    assert lines[-1].endswith(" ->")
    query = lines[-1][: -len(" ->")]
    assert answer == " " + query[::-1]


def test_corpus_is_episodes_separated_by_end_of_text():
    corpus = make_corpus(n_episodes=10, seed=1)
    assert corpus.count(END_OF_TEXT) == 10
