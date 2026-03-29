import torch

import clip
from transformers import (
    AutoModel,
    AutoProcessor,
    AutoImageProcessor,
    AutoTokenizer,
    AutoModelForCausalLM,
)


def load_clip_model(model_name="ViT-B/32", device="cuda"):
    model, _ = clip.load(model_name, device=device)

    return model


def get_clip_feature(clip_model, text, device="cuda"):
    with torch.no_grad():
        tokens = clip.tokenize([text.replace("_", " ").replace("-", " ")]).to(device)
        feats = clip_model.encode_text(tokens)

    feats /= feats.norm(dim=-1, keepdim=True)

    return feats.float()


def load_fgclip_model(model_name="qihoo360/fg-clip-large", device="cuda"):
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True).to(device)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    return {
        "model": model,
        "tokenizer": tokenizer
    }


def get_fgclip_feature(fgclip_model, texts, device="cuda"):
    model = fgclip_model['model']
    tokenizer = fgclip_model['tokenizer']

    with torch.no_grad():
        caption_input = torch.tensor(tokenizer(texts, max_length=77, padding="max_length", truncation=True).input_ids,
                                     dtype=torch.long, device=device)
        text_feature = model.get_text_features(caption_input, walk_short_pos=True)
        text_feature = text_feature / text_feature.norm(p=2, dim=-1, keepdim=True)

    return text_feature.float()


def load_siglip_model(model_name="google/siglip2-base-patch16-224", device="cuda"):
    siglip = AutoModel.from_pretrained(model_name,
                                       device_map="auto").eval()  # dim 768 #"google/siglip-so400m-patch14-384")
    processor = AutoProcessor.from_pretrained(model_name)

    return {
        "siglip": siglip,
        "processor": processor
    }


def get_siglip_feature(siglip_model, texts, device="cuda"):
    siglip = siglip_model['siglip']
    processor = siglip_model['processor']

    with torch.no_grad():
        inputs = processor(text=texts, return_tensors="pt").to(device)

        text_feat = siglip.get_text_features(**inputs)
        text_feat = text_feat / (text_feat.norm(dim=-1, keepdim=True) + 1e-12)

    return text_feat

