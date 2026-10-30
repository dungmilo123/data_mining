"""Decoder pooling must select a real token under either padding convention."""
from types import SimpleNamespace
import unittest

import torch

from runtimes.gpu.binary_worker import pooled_state


class LastTokenPoolingTests(unittest.TestCase):
    def test_left_and_right_padding_select_last_non_padding_position(self):
        hidden = torch.tensor([[[91.], [92.], [10.], [20.]],
                               [[30.], [40.], [95.], [96.]]])
        mask = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]])
        result = pooled_state(SimpleNamespace(last_hidden_state=hidden), mask, 'last')
        torch.testing.assert_close(result, torch.tensor([[20.], [40.]]))


if __name__ == '__main__':
    unittest.main()
