# Embedding t-SNE Visualizer

Visualize how words, sentences and documents cluster in embedding space using **t-SNE** (2D + 3D projections).

Uses **Ollama** + **nomic-embed-text** model to generate 768-dimensional embeddings, then reduces them for plotting.

Three separate views:
- **Single words** (colored by manual categories: animals, fruits, vehicles, royalty)
- **Sentences** (from 20 Newsgroups dataset – colored by newsgroup topic)
- **Documents/news articles** (from AG News dataset – colored by 4 classes: World / Sports / Business / Sci/Tech)

## Features

- Creates input JSON files with sampled data
- Embeds text via local Ollama server
- Produces clean 2D and 3D scatter plots with category coloring
- Saves results to `outputs/` folder
- Uses `uv` for fast & modern dependency management

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/) running locally with model pulled:
  ```bash
  ollama pull nomic-embed-text
  ollama serve          # keep this running in background
  ```

## Installation

```bash
# 1. Clone repository
git clone https://github.com/YOUR_USERNAME/embedding-tsne-visualizer.git
cd embedding-tsne-visualizer

# 2. Install dependencies with uv (recommended)
uv sync

# Alternative (classic venv + pip)
# python -m venv .venv
# source .venv/bin/activate    # Windows: .venv\Scripts\activate
# pip install -r requirements.txt
```

## Usage

```bash
# 1. Make sure Ollama is running with nomic-embed-text

# 2. Run any (or all) of the scripts:
uv run src/word_embeddings.py
uv run src/sentence_embeddings.py
uv run src/document_embeddings.py

# Or with plain python (after activation):
# python src/word_embeddings.py
```

Each script will:
- Create corresponding JSON file in `inputs/`
- Generate embeddings
- Create two plots → `outputs/XXX_tsne_2d.png` and `outputs/XXX_tsne_3d.png`

## Project Structure

```
embedding-tsne-visualizer/
├── src/
│   ├── word_embeddings.py       # colored word clusters (toy example)
│   ├── sentence_embeddings.py   # 20 Newsgroups sentences
│   └── document_embeddings.py   # AG News documents
├── inputs/                      # generated JSON files with sampled data
├── outputs/                     # generated PNG plots (2D + 3D)
├── pyproject.toml               # uv / modern project config
├── uv.lock                      # locked dependencies
├── .gitignore
└── README.md
```

## Customization Ideas

- Change `N_PER_CLASS` in sentence / document scripts to get more points
- Adjust `perplexity` and `max_iter` in TSNE calls
- Modify colors / legend / label sizes in the `plot_tsne()` function
- Add your own word list or categories in `word_embeddings.py`
- Try other Ollama embedding models (mxbai-embed-large, all-minilm, etc.)

## Dependencies (managed with uv)

Main packages used:

- numpy
- scikit-learn
- matplotlib
- requests
- datasets (huggingface_hub)

Locked versions are in `uv.lock`

## License

MIT

---

Happy embedding & clustering!  
If you find interesting clusters or want to extend this (PCA + UMAP, interactive Plotly version, etc.), feel free to open issues / PRs.
