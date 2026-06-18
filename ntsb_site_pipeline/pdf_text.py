"""Extract plain text from an NTSB PDF (PyPDF2), matching 2_full_text_extract.ipynb.

NTSB reports downloaded from the official site are typically AES-encrypted with an
empty user password. PyPDF2 needs PyCryptodome installed to decrypt AES, and the
reader must be told to decrypt with the empty password before reading pages.
"""

from __future__ import annotations

from io import BytesIO

from PyPDF2 import PdfReader


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(pdf_bytes))

    # Empty-password AES-encrypted PDFs (common for NTSB) must be decrypted first.
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                "This PDF is password-protected and cannot be opened. "
                "Please upload an unlocked NTSB report PDF."
            ) from exc

    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n".join(parts).strip()
