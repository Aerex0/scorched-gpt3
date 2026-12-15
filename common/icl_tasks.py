"""
Synthetic tasks for watching in-context learning happen in a tiny model.

GPT-3's headline result is that a big enough language model can pick up a task from a few
examples in its prompt, with no gradient updates. A 4M-parameter model trained on Shakespeare
will not show that on real benchmarks, so we build a toy version: every training "episode" is
a handful of input -> output examples that all follow the *same hidden rule*, chosen at random.

    qmd -> dmq
    hwzk -> kzwh
    ab -> ba
    <|endoftext|>

The rule is never named, so the only way to predict an output is to infer the rule from the
earlier examples in the same context. That is in-context learning, small enough to train on a
laptop. few_shot.py then measures accuracy with k = 0, 1, 2, 4, 8 examples in the prompt.
"""
import random
import string

END_OF_TEXT = "<|endoftext|>"


def _shift(s, n=1):
    return "".join(chr((ord(c) - 97 + n) % 26 + 97) for c in s)


TASKS = {
    "reverse": lambda s: s[::-1],
    "sort": lambda s: "".join(sorted(s)),
    "uppercase": lambda s: s.upper(),
    "double": lambda s: "".join(c + c for c in s),
    "shift": _shift,                          # Caesar cipher by one letter: abc -> bcd
    "first_last": lambda s: s[0] + s[-1],
}


def random_word(rng, min_len=2, max_len=5):
    return "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(min_len, max_len)))


def format_example(x, y=None):
    """'abc -> cba\\n', or the open query 'abc ->' when y is None."""
    return f"{x} -> {y}\n" if y is not None else f"{x} ->"


def make_episode(rng, task, n_examples):
    fn = TASKS[task]
    words = [random_word(rng) for _ in range(n_examples)]
    return "".join(format_example(w, fn(w)) for w in words)


def make_corpus(n_episodes=20_000, min_examples=2, max_examples=10, seed=0):
    rng = random.Random(seed)
    episodes = []
    for _ in range(n_episodes):
        task = rng.choice(list(TASKS))
        episodes.append(make_episode(rng, task, rng.randint(min_examples, max_examples)))
    return END_OF_TEXT.join(episodes) + END_OF_TEXT


def make_prompt(rng, task, k):
    """k solved examples followed by one open query; returns (prompt, expected answer)."""
    fn = TASKS[task]
    shots = make_episode(rng, task, k)
    query = random_word(rng)
    return END_OF_TEXT + shots + format_example(query), " " + fn(query)
