from transformers import CLIPProcessor, CLIPModel
import torch
from pathlib import Path
import numpy as np
import re
from sklearn.metrics.pairwise import cosine_similarity
import requests
from PIL import Image
from io import BytesIO

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
def cleaned_tokens(txt, top_k):
    cleaned_txt = []
    replacements = {
        "t-shirt": "tshirt",
        "long-sleeve": "longsleeve",
        "short-sleeve": "shortsleeve",
        "medium-sleeve": "mediumsleeve",
        "three-quarter": "threequarter",
        "v-shape": "vshape",
        "three-point": "threepoint",
        "womens": "woman",
        "women's": "woman",
        "women": "woman",
        "mens": "man",
        "men's": "man",
        "men": "man"
    }
    for t in txt:
        t = re.sub(r"[^\w\s]", "", t).lower()
        for k, v in replacements.items():
            t = t.replace(k, v)
        cleaned_txt.append(t)
    words_dict = {}
    
    for description in cleaned_txt:
        for word in description.split(" "):
            if word in words_dict:
                words_dict[word] += 1
            else:
                words_dict[word] = 1
    popular_words = dict(sorted(words_dict.items(), key=lambda x: x[1], reverse=True)[:top_k])
    all_tokens = []
    for description in cleaned_txt:
        tokens = processor.tokenizer.tokenize(description) 
        all_tokens.append(tokens)
    final_descriptions = []
    for description in all_tokens:
        cleaned_desc = [w for w in description if w not in popular_words]
        text_for_clip = " ".join(cleaned_desc)
        final_descriptions.append(text_for_clip)
        
    return final_descriptions, popular_words



def input_emb(final_emb, data, ids, top_k, alpha, img = None, text = None):
    if img is None:
        emb = encode_text(text, 0, 0, True)
    elif text is None:
        emb = encode_image(img, 0, True)
    else:
        emb = alpha * encode_image(img, 0, True) + (1-alpha) * encode_text(text, 0, 0, True)
    final_emb += np.array(emb.squeeze())
    
    sim = cosine_similarity(final_emb.reshape(1, -1), data)
    ranks = np.argsort(-sim[0])[:top_k]
    true_ranks = []
    for rank in ranks:
        true_ranks.append(rank)
    return ids[true_ranks], final_emb

def extract_img(paths):
    all_bytes = []
    failed_ids = []
    for i, url in enumerate(paths):
        try:
            r = requests.get(url, timeout=(3, 10))
            r.raise_for_status()
            if "image" not in r.headers.get("Content-Type", ""):
                raise ValueError("Not image")
            all_bytes.append(BytesIO(r.content))
        except Exception:
            print(f"FAILED: {url}")
            failed_ids.append(i)
    return all_bytes, failed_ids

def encode_image(paths, batch_size, user_input = False, path_url = False):
    if user_input:
        print('You are in user input evaluation mode')
        if path_url:
            r = requests.get(paths, timeout=(3, 10))
            img = Image.open(BytesIO(r.content)).convert("RGB")
        else:
            img = Image.open(paths).convert("RGB")

        inputs = processor(images=img, return_tensors="pt").to(device)
        with torch.no_grad():
            emb = model.get_image_features(**inputs)
        return emb / emb.norm(dim=-1, keepdim=True)
    all_embeddings = []
    if path_url:
        print(f'Size of images in encode_images: {len(paths)}')
        image_path, failed_ids = extract_img(paths)
        print('images have been loaded')
    else:
        image_path = list(Path(paths).glob("*.jpg"))
        failed_ids = []
    for i in range(0, len(image_path), batch_size):
        batch_paths = image_path[i:i+batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            emb = model.get_image_features(**inputs)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        all_embeddings.append(emb)
    return all_embeddings, failed_ids



def encode_text(raw_txt, batch_size, top_k, user_input = False):
    all_embeddings = [] 
    if user_input:
        texts, _ = cleaned_tokens([raw_txt], top_k) 
        inputs = processor(
            text=texts, 
            return_tensors="pt",
            truncation=True,
            padding = True
        ).to(device)
        with torch.no_grad():
            emb = model.get_text_features(**inputs)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb
    texts, _ = cleaned_tokens(raw_txt, top_k)
    for i in range(0, len(texts), batch_size):
        batch_txt = texts[i:i+batch_size]
        inputs = processor(
            text=batch_txt, 
            return_tensors="pt",
            truncation=True,
            padding = True
        ).to(device)
        with torch.no_grad():
            emb = model.get_text_features(**inputs)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        all_embeddings.append(emb)
    return all_embeddings


def create_embeddings(img_path = None, text = None, batch_size = 1000, top_k = 8, path_url = False):
    
    if text is None and img_path is None:
        raise ValueError("No input is provided")

    
    if img_path is None:
        text_emb = encode_text(text, batch_size, top_k)
        return None, text_emb
    elif text is None:
        img_emb = encode_image(img_path, batch_size, path_url = path_url)
        return img_emb, None
    else:
        print(f'Initial img size: {len(img_path)}')
        img_emb, failed_imgs = encode_image(img_path, batch_size, path_url = path_url)
        print(f'processing text without {len(failed_imgs)} images')
        text = [t for i, t in enumerate(text) if i not in set(failed_imgs)]
        text_emb = encode_text(text, batch_size, top_k)
        return img_emb, text_emb, failed_imgs

