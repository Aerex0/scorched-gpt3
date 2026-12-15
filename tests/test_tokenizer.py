import pytest

from common.bpe_tokenizer import END_OF_TEXT, ByteLevelBPETokenizer

CORPUS = (
    "First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
    "All:\nSpeak, speak.\n\nFirst Citizen:\nYou are all resolved rather to die than to famish?\n"
) * 20


@pytest.fixture(scope="module")
def tok():
    return ByteLevelBPETokenizer().train(CORPUS, vocab_size=400, verbose=False)


@pytest.mark.parametrize("text", [
    "First Citizen:\nBefore we proceed, hear me speak.",
    "  odd   spacing\t\ttabs\n\n\nand newlines  ",
    "unicode: café, naïve, 日本語, emoji 🎭",
    "",
])
def test_exact_round_trip(tok, text):
    # Byte-level BPE is lossless: no <unk>, no whitespace heuristics
    assert tok.decode(tok.encode(text)) == text


def test_merges_shorten_the_sequence(tok):
    text = "First Citizen: speak, speak."
    assert len(tok.encode(text)) < len(text.encode("utf-8"))


def test_end_of_text_is_one_special_token(tok):
    ids = tok.encode(f"hello{END_OF_TEXT}world")
    assert ids.count(tok.eos_id) == 1
    assert tok.decode(ids) == f"hello{END_OF_TEXT}world"
    assert tok.eos_id not in tok.encode(END_OF_TEXT, allow_special=False)


def test_vocab_size(tok):
    # A tiny corpus can run out of repeated pairs before reaching the requested size
    assert 256 < tok.vocab_size <= 400
    assert tok.eos_id == tok.vocab_size - 1


def test_special_token_text_is_not_learned_as_merges():
    tok = ByteLevelBPETokenizer().train(f"ab ab ab{END_OF_TEXT}" * 50, vocab_size=300, verbose=False)
    learned = {tok.vocab[i] for i in range(256, 256 + len(tok.merges))}
    assert not any(b"endoftext" in t or b"<|" in t for t in learned)


def test_save_and_load(tok, tmp_path):
    path = tmp_path / "tok.json"
    tok.save(path)
    loaded = ByteLevelBPETokenizer.load(path)
    text = "Before we proceed any further 🎭"
    assert loaded.encode(text) == tok.encode(text)
    assert loaded.vocab_size == tok.vocab_size
