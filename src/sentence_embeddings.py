import json
import os
import requests
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups

# Config
OLLAMA_URL = "http://skillprompt-llm.tail2f9846.ts.net"
MODEL= "nomic-embed-text:latest"
INPUT_DIR = "inputs"
OUTPUT_DIR = "outputs"
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_PER_CLASS = 8          # small number → faster; increase if you want more points
PERPLEXITY = 10

# ────────────────────────────────────────────────
# Load & sample 20 newsgroups
# ────────────────────────────────────────────────
print("Loading 20 newsgroups...")
categories = [
    "alt.atheism",
    "talk.religion.misc",
    "comp.graphics",
    "sci.space",
]
ng = fetch_20newsgroups(subset='train', categories = categories, remove=('headers', 'footers', 'quotes'),
                        random_state=42, shuffle=True)

target_names = ng.target_names  # 20 category names
data = ng.data
targets = ng.target

# Sample balanced
selected_texts = []
selected_cats = []
selected_ids = []

for cls_idx, cls_name in enumerate(target_names):
    idxs = np.where(targets == cls_idx)[0][:N_PER_CLASS]
    for i, idx in enumerate(idxs, 1):
        selected_texts.append(data[idx].strip().replace("\n", " ")[:800])  # truncate a bit
        selected_cats.append(cls_name)
        selected_ids.append(f"s{cls_idx:02d}-{i:03d}")

# Create json
items = [
    {"id": sid, "text": txt, "category": cat}
    for sid, txt, cat in zip(selected_ids, selected_texts, selected_cats)
]

json_path = os.path.join(INPUT_DIR, "sentences.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump({"items": items}, f, indent=2, ensure_ascii=False)

print(f"Created {json_path} — {len(items)} sentences")

# ────────────────────────────────────────────────
# Load
# ────────────────────────────────────────────────
with open(json_path, "r", encoding="utf-8") as f:
    loaded = json.load(f)

items = loaded["items"]
ids = [it["id"] for it in items]
texts = [it["text"] for it in items]
cats = [it["category"] for it in items]

unique_cats = sorted(set(cats))
cat_to_color = dict(zip(unique_cats, plt.cm.tab20(np.linspace(0.05, 0.85, len(unique_cats)))))

print(f"Loaded {len(texts)} sentences")

# ────────────────────────────────────────────────
# Embed (can be slow — 20×8=160 items)
# ────────────────────────────────────────────────
embeddings = []
EXPECTED_DIM = 768

for i, txt in enumerate(texts):
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": MODEL, "prompt": txt},
            timeout=90
        )
        r.raise_for_status()
        resp = r.json()
        
        if "embedding" not in resp:
            print(f"  !!! No 'embedding' key in response for {ids[i]}")
            embeddings.append([0.0] * EXPECTED_DIM)
            continue
            
        emb = resp["embedding"]
        
        if not isinstance(emb, list) or len(emb) != EXPECTED_DIM:
            print(f"  !!! Wrong shape for {ids[i]} → got length {len(emb) if isinstance(emb, list) else type(emb)}")
            embeddings.append([0.0] * EXPECTED_DIM)
            continue
            
        embeddings.append(emb)
        print(f"[{i+1}/{len(texts)}] {ids[i]} OK ({len(emb)} dim)")
        
    except Exception as e:
        print(f"  Error {ids[i]}: {e}")
        embeddings.append([0.0] * EXPECTED_DIM)

# Safety check before converting
lengths = [len(e) for e in embeddings]
if len(set(lengths)) != 1:
    print("Inconsistent lengths detected:")
    from collections import Counter
    print(Counter(lengths))
    raise ValueError("Cannot proceed – embeddings have different dimensions!")

emb_array = np.array(embeddings)
print(f"Success → shape {emb_array.shape}")

# ────────────────────────────────────────────────
# Plot
# ────────────────────────────────────────────────
def plot_tsne(reduced, title, fname, dim=2):
    fig = plt.figure(figsize=(13, 10))
    if dim == 3:
        ax = fig.add_subplot(111, projection='3d')
        for i, cat in enumerate(cats):
            ax.scatter(reduced[i,0], reduced[i,1], reduced[i,2],
                       color=cat_to_color[cat], s=70, alpha=0.75)
            ax.text(reduced[i,0], reduced[i,1], reduced[i,2], ids[i], fontsize=8)
    else:
        ax = fig.add_subplot(111)
        for i, cat in enumerate(cats):
            ax.scatter(reduced[i,0], reduced[i,1],
                       color=cat_to_color[cat], s=90, alpha=0.8)
            ax.text(reduced[i,0]+4, reduced[i,1]+4, ids[i], fontsize=9)

    ax.set_title(title)
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.grid(True, alpha=0.25)

    legend_elements = [plt.Line2D([0], [0], marker='o', color='w',
                                 label=c[:25], markerfacecolor=cat_to_color[c], markersize=9)
                       for c in unique_cats]
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.25, 1),
              title="Newsgroup", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    print(f"Saved {fname}")

print("t-SNE 2D ...")
tsne2 = TSNE(2, perplexity=PERPLEXITY, max_iter=1500, random_state=42, init='pca')
red2 = tsne2.fit_transform(emb_array)
plot_tsne(red2, "Sentences (20 Newsgroups) – t-SNE 2D", "sentences_tsne_2d.png", 2)

print("t-SNE 3D ...")
tsne3 = TSNE(3, perplexity=PERPLEXITY, max_iter=1500, random_state=42, init='pca')
red3 = tsne3.fit_transform(emb_array)
plot_tsne(red3, "Sentences (20 Newsgroups) – t-SNE 3D", "sentences_tsne_3d.png", 3)

print("Sentences done.")
