"""Model factory: U-Net with a ResNet encoder (RGB-D capable) via segmentation_models_pytorch.

The same factory builds every model in the matrix:
  teacher  -> encoder="resnet50" / "resnet101"
  student  -> encoder="resnet18"
All use in_channels=config.IN_CHANNELS (4 for RGB-D). smp adapts the ImageNet-pretrained
first convolution to the requested number of input channels automatically.
"""
import segmentation_models_pytorch as smp

import config


def build_model(encoder="resnet50", in_channels=None, num_classes=None,
                encoder_weights="imagenet"):
    in_channels = config.IN_CHANNELS if in_channels is None else in_channels
    num_classes = config.NUM_CLASSES if num_classes is None else num_classes
    return smp.Unet(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,
    )


def count_params(model):
    return sum(p.numel() for p in model.parameters())
