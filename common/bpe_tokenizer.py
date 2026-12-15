"""
Byte-level Byte Pair Encoding, the tokenizer idea introduced by GPT-2.

GPT-1's BPE worked on unicode characters, so any character missing from the training corpus
became <unk>, and the word splitting threw away exact whitespace. GPT-2 runs BPE on raw
UTF-8 *bytes* instead:

  * The base vocabulary is the 256 possible byte values, so every string (any language,
    emoji, code, odd whitespace) can be encoded with no <unk> token at all.
  * Decoding concatenates the bytes of each token, so decode(encode(text)) == text exactly.

Training works like GPT-1's BPE: count adjacent pairs, merge the most frequent pair into a new
token, repeat. One detail from GPT-2: text is first split into chunks with a regex (letters,
numbers, punctuation, whitespace, each with its leading space) and merges never cross chunk
boundaries. That stops tokens like "dog." or "dog!" from wasting vocabulary slots.

(The real GPT-2 also maps bytes to printable unicode characters so its vocab file is
readable. We keep plain bytes, which is the same thing underneath.)
"""
import json
from collections import Counter, defaultdict

import regex as re  # the `regex` package supports \p{L} (any letter) and \p{N} (any number)

# GPT-2's pre-tokenization pattern: contractions, letters, numbers, other symbols, whitespace
GPT2_SPLIT_PATTERN = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

END_OF_TEXT = "<|endoftext|>"


def merge_pair(ids, pair, new_id):
    """Replace every occurrence of `pair` in the list `ids` by `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class ByteLevelBPETokenizer:
    def __init__(self):
        self.merges = {}                                   # (id_a, id_b) -> new id, in learning order
        self.vocab = {i: bytes([i]) for i in range(256)}   # id -> the bytes it stands for
        self.special_tokens = {}                           # "<|endoftext|>" -> id
        self._cache = {}

    # ------------------------------------------------------------------ helpers
    @property
    def vocab_size(self):
        return len(self.vocab) + len(self.special_tokens)

    @property
    def eos_id(self):
        return self.special_tokens[END_OF_TEXT]

    # GPT-2 has no padding token; padded positions are hidden by the attention mask anyway,
    # so reusing <|endoftext|> for padding is the usual trick.
    pad_id = eos_id

    def _add_special_tokens(self):
        self.special_tokens = {END_OF_TEXT: len(self.vocab)}

    # ------------------------------------------------------------------ training
    def train(self, text, vocab_size, verbose=True):
        assert vocab_size > 257, "need room for 256 bytes + <|endoftext|>"
        # Unique chunks weighted by frequency (much faster than walking over the raw text).
        # "<|endoftext|>" separators are removed first: they become one special token, and
        # learning merges for their characters would waste vocabulary.
        chunk_freqs = Counter(
            chunk for part in text.split(END_OF_TEXT) for chunk in GPT2_SPLIT_PATTERN.findall(part)
        )
        chunks = [list(c.encode("utf-8")) for c in chunk_freqs]
        freqs = list(chunk_freqs.values())

        pair_counts = Counter()
        pair_to_chunks = defaultdict(set)
        for i, ids in enumerate(chunks):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += freqs[i]
                pair_to_chunks[pair].add(i)

        num_merges = vocab_size - 256 - 1   # -1 leaves room for <|endoftext|>
        for step in range(num_merges):
            if not pair_counts:
                break
            best = max(pair_counts, key=pair_counts.get)
            if pair_counts[best] < 2:
                break
            new_id = 256 + len(self.merges)
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]

            for i in list(pair_to_chunks[best]):
                ids, freq = chunks[i], freqs[i]
                for pair in zip(ids, ids[1:]):                 # remove old pair counts
                    pair_counts[pair] -= freq
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                    pair_to_chunks[pair].discard(i)
                ids = merge_pair(ids, best, new_id)
                chunks[i] = ids
                for pair in zip(ids, ids[1:]):                 # add the new ones
                    pair_counts[pair] += freq
                    pair_to_chunks[pair].add(i)

            if verbose and (step + 1) % 500 == 0:
                print(f"  BPE merge {step + 1}/{num_merges}: {self.vocab[new_id]!r}")

        self._add_special_tokens()
        self._cache = {}
        return self

    # ------------------------------------------------------------------ encoding
    def _encode_chunk(self, chunk):
        if chunk in self._cache:
            return self._cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            # Merge the pair that was learned first (lowest new id) among those present
            pairs = set(zip(ids, ids[1:]))
            best = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if best not in self.merges:
                break
            ids = merge_pair(ids, best, self.merges[best])
        self._cache[chunk] = ids
        return ids

    def encode(self, text, allow_special=True):
        """
        Text -> token ids. With allow_special, the literal string "<|endoftext|>" becomes the
        single special token (used to separate documents); otherwise it is encoded as bytes.
        """
        ids = []
        parts = text.split(END_OF_TEXT) if allow_special else [text]
        for n, part in enumerate(parts):
            if n > 0:
                ids.append(self.eos_id)
            for chunk in GPT2_SPLIT_PATTERN.findall(part):
                ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids):
        id_to_special = {i: s.encode("utf-8") for s, i in self.special_tokens.items()}
        data = b"".join(self.vocab[i] if i in self.vocab else id_to_special[i] for i in map(int, ids))
        # A sampled sequence can end in the middle of a multi-byte character
        return data.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ save / load
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": [[a, b] for (a, b) in self.merges]}, f)

    @classmethod
    def load(cls, path):
        tok = cls()
        with open(path, encoding="utf-8") as f:
            merges = json.load(f)["merges"]
        for a, b in merges:   # replay merges in order to rebuild the vocabulary
            new_id = 256 + len(tok.merges)
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        tok._add_special_tokens()
        return tok


class TiktokenGPT2Tokenizer:
    """
    OpenAI's real GPT-2 tokenizer (50,257 tokens) through the `tiktoken` package, behind the
    --tokenizer tiktoken flag for comparison. Its first use downloads ~1.5 MB of merge files.
    """

    def __init__(self):
        import tiktoken
        self.enc = tiktoken.get_encoding("gpt2")

    @property
    def vocab_size(self):
        return self.enc.n_vocab

    @property
    def eos_id(self):
        return self.enc.eot_token

    @property
    def pad_id(self):
        return self.enc.eot_token

    def encode(self, text, allow_special=True):
        return self.enc.encode(text, allowed_special={END_OF_TEXT} if allow_special else set())

    def decode(self, ids):
        return self.enc.decode([int(i) for i in ids])
