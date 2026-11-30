"""Set11 - The U-Net of the Set 11 notebooks (the teacher's), needed to load the saved weights.

A .pt file only holds the weights (state_dict), not the network, so the app builds the same
network and puts the weights in it. This file imports torch, so segmentation.py imports it
only when the tool runs (the app starts faster).

* Encoder: convolutions + max-pooling. The image gets smaller, the channels grow: *what* is there.
* Decoder: upsampling back to the input size: *where* it is.
* Skip connections: the encoder features are copied to the decoder at the same size, so the
  details lost by pooling come back (sharp borders).

    input (3x128x208)
      enc1 -------------------------------> dec1 -> 1x1 conv -> output (out_ch x 128x208)
        | pool                                ^ up
        enc2 -----------------------> dec2
          | pool                        ^ up
          enc3 ---------------> dec3
            | pool              ^ up
            +-- bottleneck -----+
"""

from __future__ import annotations

import torch
import torch.nn as nn


# Two 3x3 convolutions, each followed by BatchNorm and ReLU
def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    # out_ch = 1 (binary: one score per pixel) or 43 (one score per class and pixel)
    def __init__(self, in_ch: int = 3, out_ch: int = 1, base: int = 16) -> None:
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        # Encoder
        self.enc1 = conv_block(in_ch, c1)
        self.enc2 = conv_block(c1, c2)
        self.enc3 = conv_block(c2, c3)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(c3, c4)
        # Decoder: upsample, concatenate the skip connection, then convolve
        self.up3, self.dec3 = nn.ConvTranspose2d(c4, c3, 2, stride=2), conv_block(c3 * 2, c3)
        self.up2, self.dec2 = nn.ConvTranspose2d(c3, c2, 2, stride=2), conv_block(c2 * 2, c2)
        self.up1, self.dec1 = nn.ConvTranspose2d(c2, c1, 2, stride=2), conv_block(c1 * 2, c1)
        self.head = nn.Conv2d(c1, out_ch, 1)  # one score (logit) per pixel and output channel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))  # skip connection from enc3
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))  # from enc2
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))  # from enc1
        return self.head(d1)
