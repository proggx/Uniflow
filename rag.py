# мини RAG: задаешь вопрос по учебнику, получаешь подходящие куски текста и страницы

import sys
from pathlib import Path

import numpy as np
import pymupdf
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).parent
PDF_PATH = BASE_DIR / "data" / "books" / "Учебник_БАЗА.pdf"
VECTORS_PATH = BASE_DIR / "data" / "vectors.npy"
FIRST_PAGE, LAST_PAGE = 11, 480  # до 11 оглавление, после 480 литература
HEADER_LINES = 2  # сверху на каждой странице номер и колонтитул, они не нужны
CHUNK_SIZE = 800  # размер куска в символах
CHUNK_OVERLAP = 200  # сколько символов соседние куски делят между собой
TOP_K = 3
MODEL_NAME = "BAAI/bge-m3"


# убирает мягкие переносы и лишние пробелы
def clean_text(text):
    text = text.replace("\xad\n", "").replace("\xad", "").replace("\xa0", " ")
    return " ".join(text.split())


# читает pdf, возвращает список (номер страницы, текст)
def load_pages(pdf_path):
    pages = []
    with pymupdf.open(pdf_path) as document:
        for page in document:
            page_number = page.number + 1  # pymupdf считает с нуля
            if not FIRST_PAGE <= page_number <= LAST_PAGE:
                continue
            lines = page.get_text().splitlines()[HEADER_LINES:]
            text = clean_text("\n".join(lines))
            if text:
                pages.append((page_number, text))
    return pages


# режет каждую страницу на куски с нахлестом
def split_into_chunks(pages):
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for page_number, text in pages:
        for start in range(0, len(text), step):
            chunks.append((page_number, text[start:start + CHUNK_SIZE]))
            if start + CHUNK_SIZE >= len(text):  # дошли до конца страницы
                break
    return chunks


# переводит куски в векторы, если уже считали - берет из файла
def embed_chunks(model, chunks):
    if VECTORS_PATH.exists():
        vectors = np.load(VECTORS_PATH)
        if len(vectors) == len(chunks):
            return vectors
    texts = [text for _, text in chunks]
    vectors = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
    np.save(VECTORS_PATH, vectors)
    return vectors


# ищет TOP_K кусков, которые ближе всего к вопросу
def search(question, model, chunks, vectors):
    question_vector = model.encode(question, normalize_embeddings=True)
    scores = vectors @ question_vector  # векторы нормированы, поэтому это косинус
    best_indices = np.argsort(scores)[::-1][:TOP_K]
    return [(chunks[index][0], chunks[index][1], float(scores[index])) for index in best_indices]


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    if not PDF_PATH.exists():
        sys.exit(f"Не найден pdf: {PDF_PATH}")

    pages = load_pages(PDF_PATH)
    chunks = split_into_chunks(pages)
    print(f"Страниц: {len(pages)}, кусков: {len(chunks)}")

    model = SentenceTransformer(MODEL_NAME)
    vectors = embed_chunks(model, chunks)

    while True:
        question = input("\nВопрос (пустая строка - выход): ").strip()
        if not question:
            break
        for page_number, text, score in search(question, model, chunks, vectors):
            print(f"\n[стр. {page_number}, сходство {score:.2f}]\n{text}")


if __name__ == "__main__":
    main()
