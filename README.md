# UniFlow

Ask a question about a textbook and get the most relevant passages with page numbers.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Put the textbook into `data/books/Учебник_БАЗА.pdf`.

## Run

```
python rag.py
```

The first run downloads the model (~2 GB) and builds vectors (about a minute on GPU).
Next runs load vectors from `data/vectors.npy`.
