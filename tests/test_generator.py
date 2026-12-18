import pytest
import torch
from torch import nn

from data.loader import load_config
from models.generator import Generator
from models.reader import Reader, load_frozen_reader
from models.text_encoder import encode_word


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def generator(cfg):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg["seed"])
        return Generator(cfg)


def word_inputs(words, cfg):
    ids, _, masks = zip(*(encode_word(word, cfg) for word in words))
    rng = torch.Generator().manual_seed(cfg["seed"])
    batch = len(words)
    style = torch.randn(batch, cfg["style_dim"], generator=rng)
    noise = torch.randn(batch, cfg["max_len"], cfg["noise_dim"], generator=rng)
    return torch.stack(ids), torch.stack(masks), style, noise


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_generator_output_contract(generator, cfg, batch_size):
    words = ["cat", "abcdefghij", "a", "stop"][:batch_size]
    with torch.no_grad():
        image = generator(*word_inputs(words, cfg))

    assert image.shape == (batch_size, 1, 32, 128)
    assert image.dtype == torch.float32
    assert torch.isfinite(image).all()
    assert image.min() >= -1 and image.max() <= 1


def test_decoder_spatial_progression(generator, cfg):
    shapes = []

    def capture_shape(layer, inputs, output):
        if not shapes:
            shapes.append(tuple(inputs[0].shape))
        shapes.append(tuple(output.shape))

    for layer in generator.decoder:
        if isinstance(layer, nn.ConvTranspose2d):
            layer.register_forward_hook(capture_shape)

    with torch.no_grad():
        generator(*word_inputs(["cat"], cfg))

    assert shapes == [
        (1, 128, 1, 16),
        (1, 128, 2, 16),
        (1, 64, 4, 16),
        (1, 64, 8, 32),
        (1, 32, 16, 64),
        (1, 16, 32, 128),
    ]


@pytest.mark.parametrize("changed_input", ["ids", "noise"])
def test_generator_ignores_masked_input_values(generator, cfg, changed_input):
    ids, mask, style, noise = word_inputs(["a", "book"], cfg)
    with torch.no_grad():
        baseline = generator(ids, mask, style, noise)
        if changed_input == "ids":
            ids = ids.masked_fill(~mask, 99)
        else:
            noise = noise.masked_fill(~mask.unsqueeze(-1), 100.0)
        changed = generator(ids, mask, style, noise)
    assert torch.equal(baseline, changed)


@pytest.mark.parametrize("changed_input", ["text", "style", "noise"])
def test_generator_is_sensitive_to_each_condition(generator, cfg, changed_input):
    ids, mask, style, noise = word_inputs(["stop"], cfg)
    with torch.no_grad():
        baseline = generator(ids, mask, style, noise)
        if changed_input == "text":
            # Same character counts and length, with a different order.
            ids = encode_word("post", cfg)[0].unsqueeze(0)
        elif changed_input == "style":
            style = -style
        else:
            noise = -noise
        changed = generator(ids, mask, style, noise)
    assert (changed - baseline).abs().max().item() > 1e-6


@pytest.mark.parametrize(
    "position, incorrect_shape, message",
    [
        (0, (10,), r"IDs and mask.*\[B, 10\]"),
        (1, (2, 9), r"IDs and mask.*\[B, 10\]"),
        (2, (2, 127), r"style.*\[B, 128\]"),
        (2, (1, 128), r"style.*same batch"),
        (3, (2, 10, 7), r"noise.*\[B, 10, 8\]"),
        (3, (1, 10, 8), r"noise.*same batch"),
    ],
)
def test_generator_rejects_invalid_shapes(generator, cfg, position, incorrect_shape, message):
    inputs = list(word_inputs(["cat", "stop"], cfg))
    inputs[position] = torch.zeros(incorrect_shape, dtype=inputs[position].dtype)
    with pytest.raises(ValueError, match=message):
        generator(*inputs)


@pytest.mark.parametrize(
    "position, dtype, message",
    [
        (0, torch.int32, "int64 IDs"),
        (1, torch.int64, "boolean mask"),
        (2, torch.float64, "float32 style and noise"),
        (3, torch.int64, "float32 style and noise"),
    ],
)
def test_generator_rejects_incompatible_dtypes(generator, cfg, position, dtype, message):
    inputs = list(word_inputs(["cat"], cfg))
    inputs[position] = inputs[position].to(dtype)
    with pytest.raises(TypeError, match=message):
        generator(*inputs)


def test_generator_rejects_mismatched_device(generator, cfg):
    ids, mask, style, noise = word_inputs(["cat"], cfg)
    with pytest.raises(ValueError, match="Generator's device"):
        generator(ids, mask, style.to("meta"), noise)


def assert_finite_nonzero_gradient(tensor):
    assert tensor.grad is not None
    assert torch.isfinite(tensor.grad).all()
    assert torch.count_nonzero(tensor.grad) > 0


def test_generator_gradients_reach_conditioning_and_decoder(generator, cfg):
    ids, mask, style, noise = word_inputs(["book", "cat"], cfg)
    style.requires_grad_()
    noise.requires_grad_()
    generator(ids, mask, style, noise).square().mean().backward()

    assert_finite_nonzero_gradient(generator.text_encoder.embedding.weight)
    assert_finite_nonzero_gradient(generator.style_projection.weight)
    assert_finite_nonzero_gradient(generator.context[0].weight)
    assert_finite_nonzero_gradient(generator.decoder[0].weight)
    assert_finite_nonzero_gradient(style)
    assert_finite_nonzero_gradient(noise)
    assert torch.count_nonzero(noise.grad[~mask]) == 0
    assert torch.count_nonzero(generator.text_encoder.embedding.weight.grad[0]) == 0


def test_frozen_reader_loss_backpropagates_through_generator(generator, cfg, tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg["seed"])
        checkpoint = tmp_path / "synthetic_reader.pt"
        torch.save({"model": Reader().state_dict()}, checkpoint)
    reader = load_frozen_reader(checkpoint, bind_loss=False)
    ids, mask, style, noise = word_inputs(["book", "stop"], cfg)

    images = generator(ids, mask, style, noise)
    images.retain_grad()
    loss = reader.reader_loss(images, ids, mask.sum(dim=1))
    assert torch.isfinite(loss)
    loss.backward()

    assert_finite_nonzero_gradient(images)
    assert_finite_nonzero_gradient(generator.position_projection.weight)
    assert_finite_nonzero_gradient(generator.text_encoder.embedding.weight)
    assert not reader.training
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in reader.parameters())


def test_generator_trainable_parameter_count(generator):
    count = sum(parameter.numel() for parameter in generator.parameters() if parameter.requires_grad)
    assert count == 318_145
