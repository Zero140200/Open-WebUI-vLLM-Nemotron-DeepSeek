"""Read bounded public PDFs in an isolated, resource-limited subprocess."""
import io
import json
import resource
import sys

MAX_PDF = 12_000_000
MAX_PAGES = 650
MAX_TEXT = 1_500_000


def main():
    resource.setrlimit(resource.RLIMIT_AS, (768 * 1024**2, 768 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (25, 25))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    from pypdf import PdfReader
    data = sys.stdin.buffer.read(MAX_PDF + 1)
    if len(data) > MAX_PDF or not data.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF")
    reader = PdfReader(io.BytesIO(data), strict=False)
    if reader.is_encrypted or not 0 < len(reader.pages) <= MAX_PAGES:
        raise ValueError("Unsupported PDF")
    pages = []
    chars = 0
    for page in reader.pages:
        text = page.extract_text() or ""
        chars += len(text)
        if chars > MAX_TEXT:
            raise ValueError("PDF text limit")
        pages.append(text)
    print(json.dumps(pages, ensure_ascii=False))


if __name__ == "__main__":
    main()
