import json
import os
import requests
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from datasets import load_dataset

# Config
OLLAMA_URL = "http://skillprompt-llm.tail2f9846.ts.net"
MODEL= "nomic-embed-text:latest"
INPUT_DIR = "inputs"
OUTPUT_DIR = "outputs"
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_PER_CLASS = 15         # 4 classes × 15 = 60 documents
PERPLEXITY = 12

class_map = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}

# ────────────────────────────────────────────────
# Load ag_news (wangrongsheng/ag_news)
# ────────────────────────────────────────────────
print("Loading ag_news...")
ds = load_dataset("wangrongsheng/ag_news", split="train")

# Sample balanced
selected = []
for label in range(4):
    subset = ds.filter(lambda x: x["label"] == label)
    print("Dataset features:", ds.features)
    print("Example item:", ds[0])
    subset = subset.shuffle(seed=42).select(range(min(N_PER_CLASS, len(subset))))
    for ex in subset:
        text = ex["text"].strip()[:1500]   # ← fixed: use only "text"
        selected.append({
            "id": f"d{label}-{len(selected)+1:03d}",
            "text": text,
            "category": class_map[label]
        })

json_path = os.path.join(INPUT_DIR, "documents.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump({"items": selected}, f, indent=2, ensure_ascii=False)

print(f"Created {json_path} — {len(selected)} documents")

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
cat_to_color = {c: col for c, col in zip(unique_cats, ["#1f77b4","#ff7f0e","#2ca02c","#d62728"])}

# ────────────────────────────────────────────────
# Embed
# ────────────────────────────────────────────────
embeddings = []
for i, txt in enumerate(texts):
    try:
        r = requests.post(f"{OLLAMA_URL}/api/embeddings",
                          json={"model": MODEL, "prompt": txt}, timeout=120)
        r.raise_for_status()
        embeddings.append(r.json()["embedding"])
        print(f"[{i+1}/{len(texts)}] {ids[i]}")
    except Exception as e:
        print(f"Error {ids[i]}: {e}")
        embeddings.append([0.0]*768)

emb_array = np.array(embeddings)

# ────────────────────────────────────────────────
# Plot (same helper as sentences, but 4 colors)
# ────────────────────────────────────────────────
def plot_tsne(reduced, title, fname, dim=2):
    fig = plt.figure(figsize=(12, 9))
    if dim == 3:
        ax = fig.add_subplot(111, projection='3d')
        for i, cat in enumerate(cats):
            ax.scatter(reduced[i,0], reduced[i,1], reduced[i,2],
                       color=cat_to_color[cat], s=80, alpha=0.8)
            ax.text(reduced[i,0], reduced[i,1], reduced[i,2], ids[i], fontsize=9)
    else:
        ax = fig.add_subplot(111)
        for i, cat in enumerate(cats):
            ax.scatter(reduced[i,0], reduced[i,1],
                       color=cat_to_color[cat], s=100, alpha=0.85)
            ax.text(reduced[i,0]+5, reduced[i,1]+5, ids[i], fontsize=10)

    ax.set_title(title)
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.grid(True, alpha=0.3)

    legend_elements = [plt.Line2D([0], [0], marker='o', color='w',
                                 label=c, markerfacecolor=cat_to_color[c], markersize=10)
                       for c in unique_cats]
    ax.legend(handles=legend_elements, loc='upper right', title="Category")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    print(f"Saved {fname}")

print("t-SNE 2D ...")
tsne2 = TSNE(2, perplexity=PERPLEXITY, max_iter=2000, random_state=42, init='pca')
red2 = tsne2.fit_transform(emb_array)
plot_tsne(red2, "Documents (AG News) – t-SNE 2D", "documents_tsne_2d.png", 2)

print("t-SNE 3D ...")
tsne3 = TSNE(3, perplexity=PERPLEXITY, max_iter=2000, random_state=42, init='pca')
red3 = tsne3.fit_transform(emb_array)
plot_tsne(red3, "Documents (AG News) – t-SNE 3D", "documents_tsne_3d.png", 3)

print("Documents done.")
