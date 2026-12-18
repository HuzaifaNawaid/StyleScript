import pytest
import torch

from data.loader import IAMWordDataset, collate_words, load_config
from models.text_encoder import TextEncoder, encode_word, parse_text
from tests.test_data import iam_split


@pytest.fixture
def cfg():
    return load_config()


@pytest.mark.parametrize(
    "word, letter_ids",
    [
        ("a", [1]),
        ("cat", [3, 1, 20]),
        ("hello", [8, 5, 12, 12, 15]),
        ("abcdefghij", list(range(1, 11))),
    ],
)
def test_encode_valid_words(cfg, word, letter_ids):
    ids, length, mask = encode_word(word, cfg)
    assert length == len(letter_ids)
    assert ids.shape == mask.shape == (10,)
    assert ids.dtype == torch.int64 and mask.dtype == torch.bool
    assert ids.tolist() == letter_ids + [0] * (10 - length)
    assert mask.tolist() == [True] * length + [False] * (10 - length)
    assert parse_text(word, cfg) == [[word]]


def test_exact_alphabet_mapping(cfg):
    all_ids = []
    for word in ("abcdefghij", "klmnopqrst", "uvwxyz"):
        ids, _, mask = encode_word(word, cfg)
        all_ids.extend(ids[mask].tolist())
    assert all_ids == list(range(1, 27))


@pytest.mark.parametrize(
    "word", ["Cat", "hi!", "don't", "abc123", "abcdefghijk", "café", "a\tb", "a\rb"]
)
def test_rejects_invalid_word_and_names_it(cfg, word):
    for call, text in ((encode_word, word), (parse_text, f"cat\n{word}")):
        with pytest.raises(ValueError) as error:
            call(text, cfg)
        assert repr(word) in str(error.value)


def test_reports_maximum_and_actual_length(cfg):
    with pytest.raises(ValueError, match="has 11 letters.*Maximum length is 10"):
        encode_word("abcdefghijk", cfg)


@pytest.mark.parametrize("text", ["", "   ", "\n \r\n  "])
def test_rejects_empty_text(cfg, text):
    with pytest.raises(ValueError, match="empty"):
        parse_text(text, cfg)


def test_encode_word_rejects_empty_and_multiple_words(cfg):
    with pytest.raises(ValueError, match="empty"):
        encode_word("", cfg)
    with pytest.raises(ValueError, match="'two words'"):
        encode_word("two words", cfg)


def test_parse_text_preserves_every_newline(cfg):
    text = "\n  cat   hello  \r\n\n  book   stop \n"
    assert parse_text(text, cfg) == [[], ["cat", "hello"], [], ["book", "stop"], []]


def test_text_encoder_accepts_batched_iam_data(iam_split):
    root, split, cfg = iam_split
    dataset = IAMWordDataset(split / "manifest_train.csv", "train", cfg, root=root)
    short_word_index = next(i for i, word in enumerate(dataset.targets) if word.text == "ink")
    indices = [0, short_word_index]
    _, _, loader_ids, loader_lengths, loader_mask, _, _ = collate_words(
        [dataset[index] for index in indices]
    )
    for row, index in enumerate(indices):
        ids, length, mask = encode_word(dataset.targets[index].text, cfg)
        assert torch.equal(ids, loader_ids[row])
        assert length == loader_lengths[row].item()
        assert torch.equal(mask, loader_mask[row])

    embeddings = TextEncoder(cfg)(loader_ids, loader_mask)
    assert embeddings.shape == (2, 10, 32)
    assert embeddings.dtype == torch.float32


def test_text_encoder_preserves_order_and_zeroes_padding(cfg):
    encoder = TextEncoder(cfg)
    assert encoder.embedding.num_embeddings == 27
    assert encoder.embedding.embedding_dim == cfg["emb_dim"]
    assert encoder.embedding.padding_idx == 0
    with torch.no_grad():
        # Give each character a distinct, predictable vector for checking order.
        encoder.embedding.weight.copy_(torch.arange(27, dtype=torch.float32)[:, None].expand(-1, 32))

    stop_ids, _, stop_mask = encode_word("stop", cfg)
    post_ids, _, post_mask = encode_word("post", cfg)
    ids = torch.stack((stop_ids, post_ids))
    mask = torch.stack((stop_mask, post_mask))
    embeddings = encoder(ids, mask)

    assert torch.equal(embeddings[mask], encoder.embedding(ids[mask]))
    assert torch.count_nonzero(embeddings[~mask]).item() == 0
    assert not torch.equal(embeddings[0], embeddings[1])


def test_text_encoder_backpropagates_to_active_embedding_weights(cfg):
    encoder = TextEncoder(cfg)
    ids, _, mask = encode_word("book", cfg)
    ids[-1] = 26  # An explicitly masked letter must contribute no gradient.
    encoder(ids.unsqueeze(0), mask.unsqueeze(0)).sum().backward()

    expected_gradient = torch.zeros_like(encoder.embedding.weight)
    expected_gradient[2] = 1
    expected_gradient[11] = 1
    expected_gradient[15] = 2
    assert encoder.embedding.weight.requires_grad
    assert torch.equal(encoder.embedding.weight.grad, expected_gradient)


def test_text_encoder_rejects_wrong_input_shapes(cfg):
    encoder = TextEncoder(cfg)
    ids, _, mask = encode_word("cat", cfg)
    with pytest.raises(ValueError, match="matching shape"):
        encoder(ids, mask)
    with pytest.raises(ValueError, match="matching shape"):
        encoder(ids.unsqueeze(0), mask.unsqueeze(0)[:, :-1])


def test_text_encoder_rejects_wrong_input_dtypes(cfg):
    encoder = TextEncoder(cfg)
    ids, _, mask = encode_word("cat", cfg)
    ids, mask = ids.unsqueeze(0), mask.unsqueeze(0)
    with pytest.raises(TypeError, match="int64 IDs and a boolean mask"):
        encoder(ids.float(), mask)
    with pytest.raises(TypeError, match="int64 IDs and a boolean mask"):
        encoder(ids, mask.long())
