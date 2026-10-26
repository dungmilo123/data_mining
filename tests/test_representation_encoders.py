from types import SimpleNamespace
import unittest

import numpy as np
import torch

from reading_priority.representation_inclusion.config import RepresentationError
from reading_priority.representation_inclusion.encoders import (
    FrozenTitleEncoder, last_valid_token, validate_active_adapter)


class ToyStack:
    def __init__(self, name):
        self.name = name

    def flatten(self):
        return {self.name}

    def to_dict(self):
        return {'type': 'Stack', 'children': [{'type': 'single', 'children': [self.name]}]}


class ToyTokenizer:
    sep_token = '[SEP]'

    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        lengths = [len(text.split()) + 2 for text in texts]
        if kwargs.get('return_length'):
            return {'length': lengths}
        lengths = [min(n, kwargs['max_length']) for n in lengths]
        ids, masks = [], []
        width = max(lengths)
        for n in lengths:
            padding = [0] * (width - n)
            tokens = list(range(1, n + 1))
            ids.append(padding + tokens if self.padding_side == 'left' else tokens + padding)
            masks.append([int(i > 0) for i in ids[-1]])
        return {'input_ids': torch.tensor(ids), 'attention_mask': torch.tensor(masks)}


class ToyModel(torch.nn.Module):
    def __init__(self, dimension, adapter=None):
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.ones(1))
        self.config = SimpleNamespace(hidden_size=dimension)
        self.active_adapters = ToyStack(adapter) if adapter else None

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=(input_ids.float()[:, :, None] * self.parameter
                                                  * torch.ones(self.config.hidden_size)))


class EncoderTests(unittest.TestCase):
    def test_specter_exact_empty_abstract_separator_cls_and_frozen_parameters(self):
        model, tokenizer = ToyModel(768, 'classification'), ToyTokenizer()
        encoder = FrozenTitleEncoder('B', model, tokenizer, adapter_name='classification')
        rows = [{'id': 'a', 'title': 'Exact title', 'input_sha256': 'digest'}]
        matrix, report = encoder.encode(rows)
        self.assertEqual(tokenizer.calls[-1][0], ['Exact title[SEP]'])
        self.assertEqual(tokenizer.calls[-1][1]['max_length'], 512)
        self.assertTrue(np.array_equal(matrix, np.ones((1, 768), dtype=np.float32)))
        self.assertFalse(model.parameter.requires_grad)
        self.assertFalse(model.training)
        self.assertEqual(report['active_adapter'], 'classification')
        model.active_adapters = ToyStack('proximity')
        with self.assertRaises(RepresentationError):
            encoder.encode(rows)

    def test_adapter_set_return_type_does_not_erase_identity_or_composition(self):
        for candidate, name in [('B', 'classification'), ('C', 'proximity')]:
            model = ToyModel(768, name)
            self.assertIsInstance(model.active_adapters.flatten(), set)
            validate_active_adapter(model, candidate, name)
            with self.assertRaises(RepresentationError):
                validate_active_adapter(model, candidate, 'other')
            for composition in (
                {'type': 'Parallel', 'children': [{'type': 'single', 'children': [name]}]},
                {'type': 'Stack', 'children': [{'type': 'single', 'children': [name]}] * 2},
                {'type': 'Stack', 'children': [ToyStack(name).to_dict()]},
            ):
                model.active_adapters = SimpleNamespace(flatten=lambda: {name},
                                                       to_dict=lambda: composition)
                with self.assertRaises(RepresentationError):
                    validate_active_adapter(model, candidate, name)

    def test_real_adapters_compositions_in_isolated_runtime(self):
        try:
            from adapters.composition import Fuse, Parallel, Stack
        except ImportError:
            self.skipTest('executed separately in the locked SPECTER2 runtime')
        for candidate, name in [('B', 'classification'), ('C', 'proximity')]:
            model = ToyModel(768, name)
            model.active_adapters = Stack(name)
            self.assertEqual(model.active_adapters.flatten(), {name})
            FrozenTitleEncoder(candidate, model, ToyTokenizer(), adapter_name=name)
            for active in (None, Stack('other'), Stack(name, name), Stack(Stack(name)),
                           Parallel(name), Parallel(name, name), Fuse(name, name)):
                model.active_adapters = active
                with self.assertRaises(RepresentationError):
                    validate_active_adapter(model, candidate, name)

    def test_last_token_pooling_is_mask_aware_for_left_and_right_padding(self):
        hidden = torch.arange(2 * 4 * 3).reshape(2, 4, 3)
        for mask, last in [(torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]]), [3, 3]),
                           (torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]]), [1, 3])]:
            expected = torch.stack([hidden[i, j] for i, j in enumerate(last)])
            self.assertTrue(torch.equal(last_valid_token(hidden, mask), expected))
        with self.assertRaises(RepresentationError):
            last_valid_token(hidden, torch.zeros((2, 4)))

    def test_qwen_full_dim_normalization_no_instruction_and_truncation(self):
        tokenizer = ToyTokenizer()
        encoder = FrozenTitleEncoder('D', ToyModel(1024), tokenizer)
        rows = [{'id': 'a', 'title': 'unprompted title', 'input_sha256': 'digest'},
                {'id': 'b', 'title': 'word ' * 520, 'input_sha256': 'digest'}]
        matrix, report = encoder.encode(rows)
        self.assertEqual(matrix.shape, (2, 1024))
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)
        self.assertEqual(tokenizer.calls[-1][0], [r['title'] for r in rows])
        self.assertEqual(report['truncations'], 1)
        self.assertEqual(tokenizer.padding_side, 'left')
        self.assertEqual(tokenizer.truncation_side, 'right')
        with self.assertRaises(RepresentationError):
            encoder.encode([{**rows[0], 'Label': 5}])
        with self.assertRaises(RepresentationError):
            encoder.encode(rows, batch_size=5)


if __name__ == '__main__':
    unittest.main()
