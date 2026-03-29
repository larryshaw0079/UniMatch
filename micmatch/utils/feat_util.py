import torch
import torch.nn as nn
import numpy as np
from PIL import Image


IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


def resize(img, target_res, resize=True, to_pil=True):
    original_width, original_height = img.size
    original_channels = len(img.getbands())
    canvas = np.zeros([target_res, target_res, original_channels], dtype=np.uint8) if original_channels > 1 else np.zeros([target_res, target_res], dtype=np.uint8)
    if original_height <= original_width:
        if resize:
            img = img.resize((target_res, int(np.round(target_res * original_height / original_width))), Image.Resampling.LANCZOS)
        width, height = img.size
        img = np.asarray(img)
        vertical_padding = (target_res - height) // 2
        canvas[vertical_padding:vertical_padding+height, :] = img
    else:
        if resize:
            img = img.resize((int(np.round(target_res * original_width / original_height)), target_res), Image.Resampling.LANCZOS)
        width, height = img.size
        img = np.asarray(img)
        horizontal_padding = (target_res - width) // 2
        canvas[:, horizontal_padding:horizontal_padding+width] = img
    if to_pil:
        canvas = Image.fromarray(canvas)
    return canvas


class ChannelNorm(torch.nn.Module):

    def __init__(self, dim, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.norm = torch.nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, x):
        new_x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return new_x

class UnitNorm(torch.nn.Module):
    def __init__(self, dim, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dim = dim

    def forward(self, x):
        '''
        x: torch.Tensor [bs, C, H, W]
        '''
        assert x.shape[1] == self.dim
        norm = torch.linalg.norm(x, dim=1, keepdim=True)
        return x / norm.clamp(min=1e-8)

def positional_encoding(tensor, num_encoding_functions=8, include_input=True, log_sampling=True) -> torch.Tensor:
    r"""
    Yanked from TinyNeRF
    Apply positional encoding to the input.

    Args:
        tensor (torch.Tensor): Input tensor to be positionally encoded. # [..., d], between [-pi, pi]
        encoding_size (optional, int): Number of encoding functions used to compute
            a positional encoding (default: 6).
        include_input (optional, bool): Whether or not to include the input in the
            positional encoding (default: True).

    Returns:
    (torch.Tensor): Positional encoding of the input tensor.
    """
    # print("vertex position range:", tensor.min(), tensor.max())

    # TESTED
    # Trivially, the input tensor is added to the positional encoding.
    encoding = [tensor] if include_input else []
    frequency_bands = None
    if log_sampling:
        frequency_bands = 2.0 ** torch.linspace(
            0.0,
            num_encoding_functions - 1,
            num_encoding_functions,
            dtype=tensor.dtype,
            device=tensor.device,
        )
    else:
        frequency_bands = torch.linspace(
            2.0 ** 0.0,
            2.0 ** (num_encoding_functions - 1),
            num_encoding_functions,
            dtype=tensor.dtype,
            device=tensor.device,
        )

    for freq in frequency_bands:
        for func in [torch.sin, torch.cos]:
            encoding.append(func(tensor * freq))

    # Special case, for no positional encoding
    if len(encoding) == 1:
        return encoding[0]
    else:
        return torch.cat(encoding, dim=-1)
