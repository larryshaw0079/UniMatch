import torch
import torch.nn.functional as F
import torchvision.transforms as TF

from tqdm.auto import tqdm
from PIL import Image

from jafar.upsampler import JAFAR


MODEL_DINOV3_VITS = "dinov3_vits16"
MODEL_DINOV3_VITSP = "dinov3_vits16plus"
MODEL_DINOV3_VITB = "dinov3_vitb16"
MODEL_DINOV3_VITL = "dinov3_vitl16"
MODEL_DINOV3_VITHP = "dinov3_vith16plus"
MODEL_DINOV3_VIT7B = "dinov3_vit7b16"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MODEL_TO_NUM_LAYERS = {
    MODEL_DINOV3_VITS: 12,
    MODEL_DINOV3_VITSP: 12,
    MODEL_DINOV3_VITB: 12,
    MODEL_DINOV3_VITL: 24,
    MODEL_DINOV3_VITHP: 32,
    MODEL_DINOV3_VIT7B: 40,
}


def get_dino_model(model_name=MODEL_DINOV3_VIT7B, repo_dir="../../checkpoints/"):
    model = torch.hub.load(
        repo_or_dir=repo_dir,
        model=model_name,
        source="local",
        weights="dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth"
    )
    model.cuda()

    return model


def get_jafar_model():
    model = JAFAR()

    return model


def get_dino_feature(image, model, model_name, patch_size=16, img_size=768):
    n_layers = MODEL_TO_NUM_LAYERS[model_name]
    patch_mask_values = []
    patch_features = []

    # quantization filter for the given patch size
    patch_quant_filter = torch.nn.Conv2d(1, 1, patch_size, stride=patch_size, bias=False)
    patch_quant_filter.weight.data.fill_(1.0 / (patch_size * patch_size))

    # image resize transform to dimensions divisible by patch size
    def resize_transform(mask_image: Image,
                         image_size: int = img_size,
                         patch_size: int = patch_size,
                         ) -> torch.Tensor:
        w, h = mask_image.size
        h_patches = int(image_size / patch_size)
        w_patches = int((w * image_size) / (h * patch_size))
        return TF.to_tensor(TF.resize(mask_image, (h_patches * patch_size, w_patches * patch_size)))

    with torch.inference_mode():
        with torch.autocast(device_type='cuda', dtype=torch.float32):
            for image, mask in tqdm([(image_left, mask_left), (image_right, mask_right)], desc="Processing images"):
                # processing mask
                mask = mask.split()[-1]
                mask_resized = resize_transform(mask)
                mask_quantized = patch_quant_filter(mask_resized).squeeze().detach().cpu()
                patch_mask_values.append(mask_quantized)

                # processing image
                image = image.convert('RGB')
                image_resized = resize_transform(image)
                image_resized = TF.normalize(image_resized, mean=IMAGENET_MEAN, std=IMAGENET_STD)
                image_resized = image_resized.unsqueeze(0).cuda()

                feats = model.get_intermediate_layers(image_resized, n=range(n_layers), reshape=True, norm=True)
                dim = feats[-1].shape[1]
                # patch_features.append(feats[-1].squeeze().view(dim, -1).permute(1,0).detach().cpu())
                patch_features.append(feats[-1].squeeze().detach().cpu())

    patch_features[0] = F.normalize(patch_features[0], p=2, dim=0)
    patch_features[1] = F.normalize(patch_features[1], p=2, dim=0)

    return patch_features, patch_mask_values

