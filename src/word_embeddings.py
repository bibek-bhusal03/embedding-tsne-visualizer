import json
import os
import requests
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

# Config
OLLAMA_URL = "http://skillprompt-llm.tail2f9846.ts.net"
MODEL= "nomic-embed-text:latest"
INPUT_DIR = "inputs"
OUTPUT_DIR = "outputs"
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ────────────────────────────────────────────────
# Sample words + categories (your list)
# ────────────────────────────────────────────────
sample_words = [
    # Animals
    "cat", "dog", "bird", "fish", "lion", "tiger",
    # Fruits
    "apple", "banana", "orange", "grape", "mango",
    # Vehicles
    "car", "bike", "bus", "train", "plane",
    # Royalty
    "king", "queen", "prince", "princess"
]

categories = [
    "animal", "animal", "animal", "animal", "animal", "animal",
    "fruit", "fruit", "fruit", "fruit", "fruit",
    "vehicles", "vehicles", "vehicles", "vehicles", "vehicles",
    "royalty", "royalty", "royalty", "royalty"
]

# Create json
data = {
    "items": [
        {"text": w, "category": c}
        for w, c in zip(sample_words, categories)
    ]
}

json_path = os.path.join(INPUT_DIR, "words.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"Created {json_path}")

# ────────────────────────────────────────────────
# Load
# ────────────────────────────────────────────────
with open(json_path, "r", encoding="utf-8") as f:
    loaded = json.load(f)

items = loaded["items"]
texts = [it["text"] for it in items]
cats = [it["category"] for it in items]
unique_cats = sorted(set(cats))
cat_to_color = dict(zip(unique_cats, list(mcolors.TABLEAU_COLORS.values())[:len(unique_cats)]))

print(f"Loaded {len(texts)} words")

# ────────────────────────────────────────────────
# Embed
# ────────────────────────────────────────────────
embeddings = []
for i, txt in enumerate(texts):
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": MODEL, "prompt": txt},
            timeout=30
        )
        r.raise_for_status()
        emb = r.json()["embedding"]
        embeddings.append(emb)
        print(f"[{i+1}/{len(texts)}] Embedded '{txt}'")
    except Exception as e:
        print(f"Error '{txt}': {e}")
        embeddings.append([0.0] * 768)

emb_array = np.array(embeddings)

# ────────────────────────────────────────────────
# Plot helper
# ────────────────────────────────────────────────
def plot_tsne(reduced, title, fname, dim=2):
    fig = plt.figure(figsize=(12, 9))
    if dim == 3:
        ax = fig.add_subplot(111, projection='3d')
        for i, cat in enumerate(cats):
            ax.scatter(reduced[i,0], reduced[i,1], reduced[i,2],
                       c=cat_to_color[cat], s=80, alpha=0.8)
            ax.text(reduced[i,0], reduced[i,1], reduced[i,2], texts[i], fontsize=9)
        ax.set_zlabel("t-SNE 3")
    else:
        ax = fig.add_subplot(111)
        for i, cat in enumerate(cats):
            ax.scatter(reduced[i,0], reduced[i,1],
                       c=cat_to_color[cat], s=100, alpha=0.85)
            ax.text(reduced[i,0]+3, reduced[i,1]+3, texts[i], fontsize=10)

    ax.set_title(title)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(True, alpha=0.3)

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], marker='o', color='w',
                              label=c, markerfacecolor=cat_to_color[c], markersize=10)
                       for c in unique_cats]
    ax.legend(handles=legend_elements, loc='upper right', title="Category")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=300, bbox_inches='tight')
    plt.show()

    plt.close()
    print(f"Saved {fname}")

# ────────────────────────────────────────────────
# t-SNE
# ────────────────────────────────────────────────
print("t-SNE 2D ...")
tsne2 = TSNE(n_components=2, perplexity=8, max_iter=1500, random_state=42, init='pca')
red2 = tsne2.fit_transform(emb_array)
plot_tsne(red2, "Words – t-SNE 2D (colored by category)", "words_tsne_2d.png", dim=2)

print("t-SNE 3D ...")
tsne3 = TSNE(n_components=3, perplexity=8, max_iter=1500, random_state=42, init='pca')
red3 = tsne3.fit_transform(emb_array)
plot_tsne(red3, "Words – t-SNE 3D (colored by category)", "words_tsne_3d.png", dim=3)

print("Words done.")
