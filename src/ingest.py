from pathlib import Path
from pypdf import PdfReader


def load_pdf(file_path: str) -> list[dict]:
    reader = PdfReader(file_path)
    documents = []

    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            documents.append({
                "text": text,
                "source": Path(file_path).name,
                "page": number
            })

    return documents


if __name__ == "__main__":
    documents = load_pdf("data/raw/paper.pdf")
    print("Pages extracted:", len(documents))
    if documents:
        print(documents[0])