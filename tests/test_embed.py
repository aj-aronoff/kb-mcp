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

"""Fast tests use a fake model. The ones marked `model` load the real one:

    pytest -m model
"""

import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from kb_mcp import embed
from kb_mcp.embed import DIM, DeviceProfile, Embedder, EmbeddingUnavailable

np = pytest.importorskip("numpy")

CPU = DeviceProfile(device="cpu", batch_size=32, fp16=False)


class FakeTokenizer:
    """One token per word, between a start and an end token."""

    all_special_ids = [100, 101, 102]

    def __call__(self, texts, truncation=None, verbose=None):
        if texts == embed._KNOWN_TEXT:
            return {"input_ids": embed._KNOWN_IDS}
        assert truncation is False, "truncated counts can never exceed the limit"
        special = {"\U0001f680": 100, "[CLS]": 101, "[SEP]": 102}
        return {"input_ids": [[101, *(special.get(w, 7) for w in t.split()), 102] for t in texts]}


class FakeModel:
    """Stands in for SentenceTransformer. A vector encodes its text's length."""

    made = []
    tokenizer = FakeTokenizer()

    def __init__(self, name, **settings):
        self.name, self.settings, self.calls = name, settings, []
        self.max_seq_length = None
        FakeModel.made.append(self)

    def encode(self, texts, **settings):
        self.calls.append(settings)
        rows = np.ones((len(texts), DIM), dtype=np.float16)
        rows[:, 0] = [len(t) for t in texts]
        return rows


@pytest.fixture
def fake(monkeypatch):
    FakeModel.made, FakeModel.looked_up = [], []

    def snapshot_download(*args, **settings):
        FakeModel.looked_up.append((args, settings))
        return "/cache/model"

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeModel)
    )
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download)
    )
    return FakeModel


@pytest.fixture(autouse=True)
def no_gpu_setting(monkeypatch):
    monkeypatch.delenv("KB_GPU", raising=False)


def fake_torch(monkeypatch, cuda):
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: cuda), __version__="fake"
        ),
    )


# ── choosing a device ────────────────────────────────────────────────────────


def test_cpu_is_the_default():
    assert DeviceProfile.resolve() == CPU


@pytest.mark.parametrize("value", ["1", "true", "YES", " on "])
def test_setting_turns_the_gpu_on(monkeypatch, value):
    fake_torch(monkeypatch, cuda=True)
    monkeypatch.setenv("KB_GPU", value)
    assert DeviceProfile.resolve().device == "cuda"


@pytest.mark.parametrize("value", ["", "0", "False", "no", "off"])
def test_setting_leaves_the_gpu_off(monkeypatch, value):
    fake_torch(monkeypatch, cuda=True)
    monkeypatch.setenv("KB_GPU", value)
    assert DeviceProfile.resolve().device == "cpu"


def test_unknown_setting_is_an_error(monkeypatch):
    monkeypatch.setenv("KB_GPU", "maybe")
    with pytest.raises(ValueError, match="KB_GPU"):
        DeviceProfile.resolve()


@pytest.mark.parametrize("setting, argument, device", [("1", False, "cpu"), ("0", True, "cuda")])
def test_argument_beats_the_setting(monkeypatch, setting, argument, device):
    fake_torch(monkeypatch, cuda=True)
    monkeypatch.setenv("KB_GPU", setting)
    assert DeviceProfile.resolve(argument).device == device


def test_gpu_profile(monkeypatch):
    fake_torch(monkeypatch, cuda=True)
    assert DeviceProfile.resolve(True) == DeviceProfile("cuda", batch_size=128, fp16=True)
    assert DeviceProfile.resolve(True).max_seq_length == CPU.max_seq_length == 256


def test_gpu_that_is_not_there_raises(monkeypatch):
    fake_torch(monkeypatch, cuda=False)
    with pytest.raises(EmbeddingUnavailable, match="GPU requested"):
        DeviceProfile.resolve(True)
    monkeypatch.setenv("KB_GPU", "1")
    with pytest.raises(EmbeddingUnavailable, match="GPU requested"):
        DeviceProfile.resolve()


def test_gpu_without_torch_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(EmbeddingUnavailable, match="torch"):
        DeviceProfile.resolve(True)


@pytest.mark.parametrize("error", [OSError, RuntimeError])
def test_a_broken_install_is_explained(fake, monkeypatch, error):
    class Broken:
        def find_spec(self, name, path=None, target=None):
            if name in ("torch", "sentence_transformers"):
                raise error("libfoo.so: cannot open shared object file")

    for name in ("torch", "sentence_transformers"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [Broken(), *sys.meta_path])
    with pytest.raises(EmbeddingUnavailable, match="libfoo"):
        DeviceProfile.resolve(True)
    with pytest.raises(EmbeddingUnavailable, match="libfoo"):
        Embedder(CPU).encode_query("hello")


# ── loading ──────────────────────────────────────────────────────────────────


def test_nothing_heavy_is_imported_until_needed():
    code = (
        "import sys; from kb_mcp.embed import DeviceProfile, Embedder; "
        "Embedder(DeviceProfile.resolve()); "
        "print([m for m in ('numpy', 'torch', 'sentence_transformers') if m in sys.modules])"
    )
    src = os.path.dirname(os.path.dirname(embed.__file__))
    done = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": src},
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "[]"


def test_model_is_loaded_once_on_first_use(fake):
    embedder = Embedder(CPU)
    assert fake.made == []
    embedder.encode_query("one")
    embedder.encode_chunks(["two", "three"])
    embedder.count_too_long(["four"])
    assert len(fake.made) == 1


@pytest.mark.parametrize("package", ["numpy", "sentence_transformers", "huggingface_hub"])
def test_missing_packages_say_how_to_install(fake, monkeypatch, package):
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(EmbeddingUnavailable, match=r"pip install -e '\.\[semantic\]'"):
        Embedder(CPU).encode_query("hello")


def test_threads_share_one_model_and_take_turns(fake, monkeypatch):
    inside, overlaps, results = [], [], []

    def slowly(method):
        def wrapper(self, *args, **settings):
            overlaps.extend(inside)
            inside.append(method.__name__)
            time.sleep(0.02)
            inside.pop()
            return method(self, *args, **settings)

        return wrapper

    for owner, name in [(fake, "__init__"), (fake, "encode"), (FakeTokenizer, "__call__")]:
        monkeypatch.setattr(owner, name, slowly(getattr(owner, name)))
    embedder = Embedder(CPU)

    def work():
        embedder.encode_query("hello")
        results.append(embedder.count_too_long(["hello"]))

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert results == [0] * 4
    assert len(fake.made) == 1 and overlaps == []


@pytest.mark.parametrize("error", [OSError, ValueError, RuntimeError, Exception])
def test_missing_model_says_how_to_download_it(fake, monkeypatch, error):
    def not_cached(*args, **settings):
        raise error("not in the cache")

    monkeypatch.setattr(sys.modules["huggingface_hub"], "snapshot_download", not_cached)
    with pytest.raises(EmbeddingUnavailable, match=embed.REVISION) as caught:
        Embedder(CPU).encode_query("hello")
    assert "KB_GPU" not in str(caught.value)
    with pytest.raises(EmbeddingUnavailable, match="unset KB_GPU"):
        Embedder(DeviceProfile("cuda", 128, True)).encode_query("hello")


def test_the_download_command_replaces_what_loading_needs(fake):
    shell, flag, code = shlex.split(embed._DOWNLOAD)
    assert (shell, flag) == ("python", "-c")
    exec(code, {})
    assert fake.looked_up == [
        (
            (embed.MODEL,),
            {
                "revision": embed.REVISION,
                "allow_patterns": embed._FILES,
                "force_download": True,
            },
        )
    ]


def test_damaged_tokenizer_is_refused_every_time(fake, monkeypatch):
    monkeypatch.setattr(fake, "tokenizer", lambda *a, **s: {"input_ids": [2, 1, 1, 3]})
    embedder = Embedder(CPU)
    for _ in range(2):  # the bad model must not be kept after the first refusal
        with pytest.raises(EmbeddingUnavailable, match="tokenizer"):
            embedder.encode_query("hello")


@pytest.mark.parametrize(
    "profile, precision",
    [(CPU, {}), (DeviceProfile("cuda", 128, True), {"dtype": "float16"})],
)
def test_the_profile_reaches_the_model(fake, profile, precision):
    Embedder(profile).encode_chunks(["hello"])
    (model,) = fake.made
    assert fake.looked_up == [
        (
            (embed.MODEL,),
            {
                "revision": embed.REVISION,
                "allow_patterns": embed._FILES,
                "local_files_only": True,
            },
        )
    ]
    assert model.name == "/cache/model"
    assert model.settings == {
        "device": profile.device,
        "local_files_only": True,
        "model_kwargs": precision,
    }
    assert model.max_seq_length == profile.max_seq_length
    assert model.calls[0]["batch_size"] == profile.batch_size


# ── output ───────────────────────────────────────────────────────────────────


def test_chunks_are_unit_float32_rows_in_order(fake):
    vectors = Embedder(CPU).encode_chunks(["a", "a" * 9, "aaa"])
    assert vectors.shape == (3, DIM) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    assert list(np.argsort(vectors[:, 0])) == [0, 2, 1]


def test_query_is_the_same_vector_as_that_chunk(fake):
    embedder = Embedder(CPU)
    query = embedder.encode_query("hello")
    assert query.shape == (DIM,) and query.dtype == np.float32
    assert np.array_equal(query, embedder.encode_chunks(["hello"])[0])


def test_no_chunks_gives_an_empty_table_without_the_model(fake):
    vectors = Embedder(CPU).encode_chunks([])
    assert vectors.shape == (0, DIM) and vectors.dtype == np.float32
    assert Embedder(CPU).count_too_long([]) == 0
    assert fake.made == []


@pytest.mark.parametrize("value", [0, float("nan"), float("inf")])
def test_a_vector_without_direction_raises(fake, monkeypatch, value):
    def encode(self, texts, **settings):
        rows = np.ones((len(texts), DIM), dtype=np.float32)
        rows[1] = value
        return rows

    monkeypatch.setattr(fake, "encode", encode)
    with pytest.raises(ValueError, match="no direction"):
        Embedder(CPU).encode_chunks(["a", "b"])


def test_a_model_of_the_wrong_size_raises(fake, monkeypatch):
    monkeypatch.setattr(fake, "encode", lambda self, texts, **s: np.ones((len(texts), 768)))
    with pytest.raises(ValueError, match="768"):
        Embedder(CPU).encode_query("hello")


def test_nothing_goes_to_stdout(fake, capsys):
    Embedder(CPU).encode_chunks(["hello"])
    assert fake.made[0].calls[0]["show_progress_bar"] is False
    assert capsys.readouterr().out == ""


# ── input ────────────────────────────────────────────────────────────────────


INVISIBLE = ["\u200b", "\ufeff", "\u00ad", "\x00 \x07", "\ufffd", "\u0301", "\ufe0f"]


@pytest.mark.parametrize("blank", ["", "  \n\t", *INVISIBLE])
def test_blank_text_raises(fake, blank):
    with pytest.raises(ValueError, match="blank"):
        Embedder(CPU).encode_query(blank)
    with pytest.raises(ValueError, match="text 1 is blank"):
        Embedder(CPU).encode_chunks(["fine", blank])


@pytest.mark.parametrize("bad", ["one string", ["fine", None], [b"bytes"]])
def test_wrong_types_raise(fake, bad):
    with pytest.raises(TypeError):
        Embedder(CPU).encode_chunks(bad)
    with pytest.raises(TypeError):
        Embedder(CPU).count_too_long(bad)


def test_a_broken_character_names_the_text(fake):
    with pytest.raises(ValueError, match="text 1 has a broken character"):
        Embedder(CPU).encode_chunks(["fine", "hello\ud800"])


def test_text_the_model_does_not_know_raises(fake):
    with pytest.raises(ValueError, match="text 0 has nothing in it"):
        Embedder(CPU).encode_query("\U0001f680 \U0001f680")
    with pytest.raises(ValueError, match="text 0 has nothing in it"):
        Embedder(CPU).encode_query("[SEP] [CLS]")
    Embedder(CPU).encode_query("launch \U0001f680")


def test_only_what_the_model_reads_counts_as_known(fake):
    unknown = "\U0001f680 "
    texts = [unknown * 253 + "word", unknown * 254 + "word"]  # the last it reads, and past it
    assert list(Embedder(CPU).problems(texts)) == [1]


def test_problems_lets_an_index_skip_the_bad_texts(fake):
    texts = ["good", "\ufffd", "also good", "\U0001f680", "bad\udc80"]
    embedder = Embedder(CPU)
    problems = embedder.problems(texts)
    assert list(problems) == [1, 3, 4] and all(problems.values())
    usable = [text for i, text in enumerate(texts) if i not in problems]
    assert embedder.encode_chunks(usable).shape == (2, DIM)
    assert embedder.problems(usable) == embedder.problems([]) == {}


def test_bad_texts_are_found_without_loading_the_model(fake):
    assert list(Embedder(CPU).problems(["", "\ud800"])) == [0, 1]
    assert Embedder(CPU).count_too_long(["", "\ud800"]) == 0
    assert fake.made == []


def test_invisible_characters_inside_text_are_fine(fake):
    assert Embedder(CPU).encode_query("zero\u200bwidth").shape == (DIM,)


def test_errors_never_quote_the_text(fake):
    with pytest.raises(TypeError) as caught:
        Embedder(CPU).encode_chunks("LICENSED PASSAGE")
    assert "LICENSED" not in str(caught.value)


def test_counting_texts_over_the_limit(fake):
    texts = [" ".join(["w"] * n) for n in (1, 254, 255, 400)]
    assert Embedder(CPU).count_too_long(texts) == 2


# ── the real model ───────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def real():
    pytest.importorskip("sentence_transformers")
    embedder = Embedder(CPU)
    try:
        embedder._load()
    except EmbeddingUnavailable as exc:
        pytest.skip(str(exc))
    return embedder


@pytest.mark.model
def test_real_vectors(real):
    texts = ["A cat sat on the mat.", "Queue managers store messages.", "word " * 50]
    vectors = real.encode_chunks(texts)
    assert vectors.shape == (3, DIM) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    for text, vector in zip(texts, vectors):  # a batch is padded; one alone is not
        assert np.allclose(real.encode_query(text), vector, atol=1e-5)


@pytest.mark.model
def test_real_model_ranks_a_paraphrase_first(real):
    query = real.encode_query("How do I stop the program from starting twice?")
    chunks = real.encode_chunks(
        ["The bakery opens at seven.", "A lock file prevents a second copy from running."]
    )
    scores = chunks @ query
    assert scores[1] > scores[0] + 0.1


@pytest.mark.model
def test_real_token_limit(real):
    # [CLS] and [SEP] take two of the 256.
    assert real.count_too_long(["word " * 254, "word " * 255]) == 1
    at_limit, over = real.encode_chunks(["word " * 254, "word " * 254 + "zebra"])
    assert np.allclose(at_limit, over, atol=1e-6), "text past the limit is ignored"


@pytest.mark.model
def test_real_model_sees_nothing_in_what_we_call_blank(real):
    tokenizer = real._load().tokenizer
    for text in INVISIBLE:
        assert len(tokenizer(text)["input_ids"]) == 2, ascii(text)  # [CLS] and [SEP]
    for text in ("a", "7", "?", "\u00e9", "\u65e5"):  # and something in what we do not
        assert len(tokenizer(text)["input_ids"]) > 2, ascii(text)


@pytest.mark.model
def test_real_unknown_text(real):
    good = ["rocket", "go \U0001f680", "[SEP] tokens"]
    bad = [
        "\U0001f680", "\U0001f98a\U0001f680", "[SEP]", "[PAD] [MASK]",
        "\U0001f680 " * 254 + "go",
    ]
    assert list(real.problems(good + bad)) == [3, 4, 5, 6, 7]


@pytest.mark.model
def test_real_half_precision_still_gives_unit_float32(real):
    vectors = Embedder(DeviceProfile("cpu", 32, fp16=True)).encode_chunks(["A cat sat."])
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    assert np.allclose(vectors, real.encode_chunks(["A cat sat."]), atol=1e-2)


@pytest.mark.model
def test_real_model_with_half_its_files(real, tmp_path, monkeypatch):
    import huggingface_hub

    cached = huggingface_hub.snapshot_download(
        embed.MODEL,
        revision=embed.REVISION,
        allow_patterns=embed._FILES,
        local_files_only=True,
    )
    tokenizer_files = shutil.ignore_patterns("*token*", "vocab.txt")
    shutil.copytree(cached, tmp_path / "model", ignore=tokenizer_files)
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda *a, **s: str(tmp_path / "model")
    )
    with pytest.raises(EmbeddingUnavailable, match="tokenizer"):
        Embedder(CPU).encode_query("hello")


@pytest.mark.model
def test_real_model_with_a_cut_off_weights_file(real, tmp_path, monkeypatch):
    import huggingface_hub

    cached = huggingface_hub.snapshot_download(
        embed.MODEL,
        revision=embed.REVISION,
        allow_patterns=embed._FILES,
        local_files_only=True,
    )
    # copyfile, because the cached files are read-only and a plain copy would be too.
    shutil.copytree(cached, tmp_path / "model", copy_function=shutil.copyfile)
    with open(tmp_path / "model" / "model.safetensors", "r+b") as weights:
        weights.truncate(1000)
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda *a, **s: str(tmp_path / "model")
    )
    with pytest.raises(EmbeddingUnavailable, match="download the model again"):
        Embedder(CPU).encode_query("hello")


@pytest.mark.model
def test_real_model_ignores_a_folder_of_the_same_name(real, tmp_path, monkeypatch):
    (tmp_path / embed.MODEL).mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert np.allclose(Embedder(CPU).encode_query("hello"), real.encode_query("hello"))


@pytest.mark.model
def test_real_model_missing_from_the_cache(tmp_path):
    code = (
        "from kb_mcp.embed import *\n"
        "try: Embedder(DeviceProfile.resolve()).encode_query('x')\n"
        "except EmbeddingUnavailable as e: print('UNAVAILABLE' if 'download' in str(e) else e)"
    )
    src = os.path.dirname(os.path.dirname(embed.__file__))
    env = {**os.environ, "PYTHONPATH": src, "HF_HOME": str(tmp_path)}
    env.pop("HF_HUB_CACHE", None)
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.stdout.strip() == "UNAVAILABLE", done.stderr[-500:]


@pytest.mark.model
def test_real_torch_refuses_a_gpu_it_cannot_use():
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("this machine can use its GPU")
    with pytest.raises(EmbeddingUnavailable, match=torch.__version__.split("+")[0]):
        DeviceProfile.resolve(True)
