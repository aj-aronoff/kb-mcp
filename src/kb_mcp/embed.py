# kb-mcp - an MCP server over a chunked, citation-carrying knowledge base.
# Copyright (C) 2026  Avram (A.J.) Aronoff
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option) any
# later version. It is distributed WITHOUT ANY WARRANTY; without even the implied
# warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# Affero General Public License for more details, in LICENSE or at
# <https://www.gnu.org/licenses/>.

"""Turn text into vectors, for semantic search.

This is the only file that asks whether there is a GPU. Everything else is given
a DeviceProfile, so both paths are the same code.

The heavy packages are imported on first use, not here: importing them takes up
to a minute and a half, and most runs of the server never need them.
"""

import os
import threading
import unicodedata
from dataclasses import dataclass

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Pinned, so an index and the queries sent to it always come from the same weights.
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIM = 384
# What this model's tokenizer makes of two words. See _load.
_KNOWN_TEXT, _KNOWN_IDS = "hello world", [101, 7592, 2088, 102]

_INSTALL = (
    "pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
    "  pip install -e '.[semantic]'"
)
# The files this needs. The repository also holds other formats of the same model,
# and without this a cache that lacks those would count as incomplete.
_FILES = ["*.json", "*.txt", "*.safetensors"]
# Forced, because a plain download keeps a damaged file that is already there.
_DOWNLOAD = (
    'python -c "from huggingface_hub import snapshot_download as get; '
    f"get('{MODEL}', revision='{REVISION}', allow_patterns={_FILES}, "
    'force_download=True)"'
)
_ON = {"1", "true", "yes", "on"}
_OFF = {"", "0", "false", "no", "off"}
# What importing torch can raise: absent, a missing library, a mismatched version.
_BROKEN_INSTALL = (ImportError, OSError, RuntimeError)


class EmbeddingUnavailable(RuntimeError):
    """Semantic search cannot run here; the message says what to do about it."""


def _missing(exc):
    """The error for packages that are absent or broken, with how to install them."""
    return EmbeddingUnavailable(
        f"Semantic search needs extra packages ({exc}). Install them:\n  {_INSTALL}"
    )


@dataclass(frozen=True)
class DeviceProfile:
    """Where the model runs, and the settings that suit it. Make one with ``resolve``."""
    device: str  # "cpu" or "cuda"
    batch_size: int
    fp16: bool
    # A fact about the model, not the device: it was trained at 256 tokens, and
    # longer input gives worse vectors on any hardware.
    max_seq_length: int = 256

    @classmethod
    def resolve(cls, want_gpu: bool | None = None) -> "DeviceProfile":
        """Choose the device: the argument, else KB_GPU, else the CPU.

        Asking for a GPU that is not usable raises. Falling back to the CPU would
        report success for something that did not happen.
        """
        if want_gpu is None:
            setting = os.environ.get("KB_GPU", "").strip().lower()
            if setting not in _ON | _OFF:
                raise ValueError(f"KB_GPU must be 1 or 0, not {setting!r}")
            want_gpu = setting in _ON
        if not want_gpu:
            # 32, not more: 128 was slower here (11.2 s against 8.9 s, 553 chunks).
            return cls(device="cpu", batch_size=32, fp16=False)
        try:
            import torch
        except _BROKEN_INSTALL as exc:
            raise EmbeddingUnavailable(f"GPU requested, but torch: {exc}") from exc
        if not torch.cuda.is_available():
            raise EmbeddingUnavailable(
                "GPU requested, but this torch cannot use one "
                f"(torch {torch.__version__}). Unset KB_GPU or drop --gpu to use the "
                "CPU, or install a CUDA build of torch."
            )
        return cls(device="cuda", batch_size=128, fp16=True)


class Embedder:
    """The embedding model, loaded the first time it is needed."""

    def __init__(self, profile: DeviceProfile):
        self.profile = profile
        self._model = None
        # The server may run searches on several threads. They would load the model
        # twice, and its tokenizer fails if two use it at once.
        self._lock = threading.RLock()

    def encode_chunks(self, texts):
        """One unit-length float32 row per text, in order: shape (n, DIM).

        Raises ValueError if any text is in ``problems(texts)``.
        """
        return self._encode(_typed(texts))

    def encode_query(self, text):
        """A unit-length float32 vector: shape (DIM,)."""
        return self._encode(_typed([text]))[0]

    def problems(self, texts) -> dict[int, str]:
        """Which texts cannot be searched by meaning: {position: reason}.

        The model gives these a normal-looking vector that matches at random, so
        an index must leave them out. Reasons never quote the text.
        """
        texts = _typed(texts)
        found = {i: why for i, text in enumerate(texts) if (why := _problem(text))}
        rest = [i for i in range(len(texts)) if i not in found]
        for i, ids in zip(rest, self._tokens([texts[i] for i in rest])):
            # [UNK], and control words such as [SEP] written out in the text.
            empty = self._load().tokenizer.all_special_ids
            # Without the start and end tokens, and no further than the model reads.
            seen = ids[1:-1][: self.profile.max_seq_length - 2]
            if all(token in empty for token in seen):
                found[i] = "has nothing in it that the model knows"
        return dict(sorted(found.items()))

    def count_too_long(self, texts) -> int:
        """How many texts the model would cut short. It does so without warning."""
        texts = [text for text in _typed(texts) if not _problem(text)]
        return sum(len(ids) > self.profile.max_seq_length for ids in self._tokens(texts))

    def _tokens(self, texts):
        """Each text's token ids, uncut, with the start and end tokens."""
        if not texts:
            return []
        with self._lock:
            tokenizer = self._load().tokenizer
            return tokenizer(texts, truncation=False, verbose=False)["input_ids"]

    def _encode(self, texts):
        """Vectors for ``texts``, checked and scaled to length 1."""
        try:
            import numpy as np
        except ImportError as exc:
            raise _missing(exc) from exc

        if not texts:
            return np.zeros((0, DIM), dtype=np.float32)
        for position, reason in self.problems(texts).items():
            raise ValueError(f"text {position} {reason}")
        with self._lock:
            raw = self._load().encode(
                texts,
                batch_size=self.profile.batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        # To float32 before normalising: FAISS needs it, and a GPU gives float16,
        # which is too coarse to get a length of exactly 1.
        vectors = np.asarray(raw, dtype=np.float32)
        if vectors.shape != (len(texts), DIM):
            raise ValueError(f"model gave {vectors.shape}, not {(len(texts), DIM)}")
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not (np.isfinite(lengths).all() and (lengths > 0).all()):
            raise ValueError("model gave a vector with no direction (zero or not finite)")
        return vectors / lengths

    def _load(self):
        """The model, loaded from this machine on the first call. Never downloads it."""
        if self._model is None:
            try:
                from huggingface_hub import snapshot_download
                from sentence_transformers import SentenceTransformer
            except _BROKEN_INSTALL as exc:
                raise _missing(exc) from exc
            try:
                # Loaded by full path: given the bare name, the library would prefer a
                # folder of that name in the current directory, whatever is in it.
                path = snapshot_download(
                    MODEL, revision=REVISION, allow_patterns=_FILES, local_files_only=True
                )
                model = SentenceTransformer(
                    path,
                    device=self.profile.device,
                    local_files_only=True,  # never a surprise download
                    model_kwargs={"dtype": "float16"} if self.profile.fp16 else {},
                )
                # A half-downloaded model still loads, with an empty tokenizer, and
                # every vector it gives is wrong.
                if list(model.tokenizer(_KNOWN_TEXT)["input_ids"]) != _KNOWN_IDS:
                    raise ValueError("its tokenizer is missing or damaged")
            except Exception as exc:  # a damaged file raises whatever its reader likes
                gpu = self.profile.device == "cuda"
                raise EmbeddingUnavailable(
                    f"The embedding model could not be loaded from this machine "
                    f"({type(exc).__name__}: {exc}). "
                    f"{'Try the CPU: unset KB_GPU or drop --gpu. ' if gpu else ''}"
                    f"To download the model again, about 90 MB:\n  {_DOWNLOAD}"
                ) from exc
            model.max_seq_length = self.profile.max_seq_length
            self._model = model
        return self._model


def _invisible(character) -> bool:
    """Would the model's tokenizer drop this? Zero-width spaces and accents, too."""
    category = unicodedata.category(character)
    return (
        character.isspace()
        or character == "\ufffd"
        or category == "Mn"
        or category.startswith("C")
    )


def _problem(text) -> str | None:
    """What is wrong with the characters of ``text``, if anything."""
    if all(map(_invisible, text)):
        return "is blank"
    if any("\ud800" <= character <= "\udfff" for character in text):
        # Half a character, from a bad decode. The tokenizer refuses the whole batch.
        return "has a broken character in it"
    return None


def _typed(texts) -> list[str]:
    """``texts`` as a list, or TypeError. One string would be read letter by letter."""
    if isinstance(texts, str):
        raise TypeError("expected a list of texts, not one string")
    texts = list(texts)
    for position, text in enumerate(texts):
        if not isinstance(text, str):
            raise TypeError(f"text {position} is {type(text).__name__}, not str")
    return texts
