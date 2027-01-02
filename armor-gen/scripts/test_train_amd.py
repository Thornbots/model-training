import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
import check_amd  # noqa: E402
import train_amd  # noqa: E402

F = torch.nn.functional


class Workarounds(unittest.TestCase):
    def setUp(self):
        for name in ('conv2d', 'batch_norm'):  # undo the patches after each test
            p = mock.patch.object(F, name, getattr(F, name))
            p.start()
            self.addCleanup(p.stop)
        cudnn = torch.backends.cudnn
        self.addCleanup(setattr, cudnn, 'depthwise_kernel', getattr(cudnn, 'depthwise_kernel', 'auto'))
        self.set_rocm('7.2.0')

    def set_rocm(self, version):
        p = mock.patch.object(torch.version, 'rocm', version, create=True)
        p.start()
        self.addCleanup(p.stop)

    def test_new_build_only_changes_depthwise_kernels(self):
        conv, norm = F.conv2d, F.batch_norm
        self.set_rocm('10.2.0')
        for arch in ('gfx1030', 'gfx1200'):
            self.assertEqual(train_amd.apply_workarounds(arch), ["PyTorch's own depthwise kernels"])
        self.assertEqual(torch.backends.cudnn.depthwise_kernel, 'native')
        self.assertIs(F.conv2d, conv)
        self.assertIs(F.batch_norm, norm)

    def test_each_card_gets_its_own(self):
        conv, norm = F.conv2d, F.batch_norm
        self.assertEqual(train_amd.apply_workarounds('gfx1100'), [])
        self.assertEqual(len(train_amd.apply_workarounds('gfx1030')), 1)
        self.assertIs(F.conv2d, conv)
        self.assertIsNot(F.batch_norm, norm)
        F.batch_norm = norm
        self.assertEqual(len(train_amd.apply_workarounds('gfx1200')), 1)
        self.assertIsNot(F.conv2d, conv)
        self.assertIs(F.batch_norm, norm)

    def test_only_grouped_convolutions_leave_16_bit(self):
        seen = []

        def spy(x, w, *rest):
            seen.append((x.dtype, torch.is_autocast_enabled('cpu')))
            return stock(x, w, *rest)
        stock = F.conv2d
        F.conv2d = train_amd.grouped_conv_32bit(spy)
        x = torch.randn(2, 8, 16, 16, requires_grad=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            plain = torch.nn.Conv2d(8, 8, 3, padding=1)(x)
            layer = torch.nn.Conv2d(8, 8, 3, padding=1, groups=8)
            grouped = layer(x.to(torch.bfloat16))
        self.assertEqual(seen, [(torch.float32, True), (torch.float32, False)])
        self.assertEqual((plain.dtype, grouped.dtype), (torch.bfloat16, torch.bfloat16))
        grouped.float().sum().backward()
        self.assertEqual(layer.weight.grad.dtype, torch.float32)

    def test_batch_norm_result_is_unchanged(self):
        x, layer = torch.randn(4, 3, 8, 8), torch.nn.BatchNorm2d(3)
        want = F.batch_norm(x, None, None, layer.weight, layer.bias, training=True)
        train_amd.apply_workarounds('gfx1032')
        self.assertTrue(torch.equal(F.batch_norm(x, None, None, layer.weight, layer.bias, training=True), want))


class Check(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.Conv2d(8, 8, 3, padding=1, groups=8),
                                         torch.nn.Conv2d(8, 8, 3, padding=1, groups=8))

    def test_same_kind_is_checked_once(self):
        self.assertEqual(len(check_amd.distinct_convs(self.model, 16, 16)), 2)

    def test_right_result_passes_and_unwritten_output_fails(self):
        layer = self.model[1]
        self.assertLess(max(check_amd.errors(layer, (8, 16, 16), 2, 'cpu', torch.float32)), 1e-6)
        stock, calls = F.conv2d, []

        def broken(*args):  # as on gfx12: only the first group is written
            out = stock(*args)
            calls.append(1)
            return out if len(calls) <= 2 else out * (torch.arange(8) < 1).view(1, 8, 1, 1)
        with mock.patch.object(F, 'conv2d', broken):
            self.assertGreater(check_amd.errors(layer, (8, 16, 16), 2, 'cpu', torch.float32)[0], 0.5)

    def test_nan_counts_as_wrong(self):
        with mock.patch.object(check_amd, 'run', side_effect=[[torch.ones(2)] * 3] + [[torch.full((2,), float('nan'))] * 3] * 2):
            self.assertEqual(check_amd.errors(self.model[0], (3, 8, 8), 1, 'cpu', torch.float32), [float('inf')] * 3)


if __name__ == '__main__':
    unittest.main()
