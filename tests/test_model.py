"""Architecture checks use random initialization only to test model structure."""

import importlib.util
import unittest


HAS_TORCH = bool(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"))


@unittest.skipUnless(HAS_TORCH, "PyTorch and torchvision are required for model checks")
class MobileNetV2Tests(unittest.TestCase):
    def test_four_class_head_frozen_features_and_cpu_forward(self):
        import torch

        from agrivision.model import DEFAULT_IMAGE_SIZE, NUM_CLASSES, create_model

        # No pretrained download is needed for a structural shape test.
        model = create_model(pretrained=False, freeze_features=True)
        self.assertEqual(model.classifier[1].out_features, NUM_CLASSES)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.features.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.classifier.parameters()))
        self.assertTrue(all(torch.isfinite(parameter).all().item() for parameter in model.parameters()))

        model.eval()
        with torch.inference_mode():
            output = model(torch.zeros(1, 3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))
        self.assertEqual(tuple(output.shape), (1, 4))
        self.assertTrue(torch.isfinite(output).all().item())

    @unittest.skipUnless(HAS_TORCH and __import__("torch").cuda.is_available(), "CUDA is not available")
    def test_cuda_forward_when_available(self):
        import torch

        from agrivision.model import DEFAULT_IMAGE_SIZE, create_model

        model = create_model(pretrained=False).to("cuda").eval()
        with torch.inference_mode():
            output = model(torch.zeros(1, 3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE, device="cuda"))
        self.assertEqual(tuple(output.shape), (1, 4))
        self.assertTrue(torch.isfinite(output).all().item())


if __name__ == "__main__":
    unittest.main()
