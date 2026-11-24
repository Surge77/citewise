from pathlib import Path

import pytest
from pypdf.errors import PdfReadError

from citewise import indexing
from citewise.chunking import Chunk
from citewise.indexing import index_directory
from citewise.ingest import Document, load_pdf
from citewise.store import ChunkStore

from tests.pdf_factory import make_pdf_bytes

MAX_CHARS = 500


def stored_texts(store: ChunkStore) -> list[str]:
    return [chunk.text for chunk in store.all_chunks()]


def test_replacing_a_pdf_removes_the_old_versions_chunks(tmp_path, keyword_embedder):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    store = ChunkStore(None, "replaced-pdf", keyword_embedder)
    (data_dir / "notes.pdf").write_bytes(make_pdf_bytes("Old sql notes."))
    index_directory(data_dir, store, MAX_CHARS)

    (data_dir / "notes.pdf").write_bytes(make_pdf_bytes("New chart notes."))
    index_directory(data_dir, store, MAX_CHARS)

    assert stored_texts(store) == ["New chart notes."]


def test_deleting_a_pdf_removes_its_chunks(tmp_path, keyword_embedder):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    store = ChunkStore(None, "deleted-pdf", keyword_embedder)
    (data_dir / "keep.pdf").write_bytes(make_pdf_bytes("Keep these sql notes."))
    (data_dir / "gone.pdf").write_bytes(make_pdf_bytes("Remove these chart notes."))
    index_directory(data_dir, store, MAX_CHARS)

    (data_dir / "gone.pdf").unlink()
    index_directory(data_dir, store, MAX_CHARS)

    assert stored_texts(store) == ["Keep these sql notes."]


def test_reindexing_unchanged_pdfs_keeps_their_chunks(tmp_path, keyword_embedder):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    store = ChunkStore(None, "unchanged-pdf", keyword_embedder)
    (data_dir / "notes.pdf").write_bytes(make_pdf_bytes("Sql notes."))
    index_directory(data_dir, store, MAX_CHARS)

    added = index_directory(data_dir, store, MAX_CHARS)

    assert added == {"notes.pdf": 0}
    assert stored_texts(store) == ["Sql notes."]


def test_indexes_each_pdf_before_parsing_the_next(tmp_path, keyword_embedder, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    store = ChunkStore(None, "streamed-pdfs", keyword_embedder)
    (data_dir / "a.pdf").write_bytes(make_pdf_bytes("Sql notes."))
    (data_dir / "b.pdf").write_bytes(make_pdf_bytes("Chart notes."))
    events: list[str] = []
    store_add = store.add

    def recording_load_pdf(path: Path) -> Document:
        events.append(f"parse {path.name}")
        return load_pdf(path)

    def recording_add(chunks: list[Chunk]) -> None:
        events.append(f"index {chunks[0].doc_name}")
        store_add(chunks)

    monkeypatch.setattr(indexing, "load_pdf", recording_load_pdf)
    monkeypatch.setattr(store, "add", recording_add)

    added = index_directory(data_dir, store, MAX_CHARS)

    assert events == ["parse a.pdf", "index a.pdf", "parse b.pdf", "index b.pdf"]
    assert added == {"a.pdf": 1, "b.pdf": 1}


def test_unreadable_pdf_raises_and_keeps_chunks_of_missing_pdfs(tmp_path, keyword_embedder):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    store = ChunkStore(None, "unreadable-pdf", keyword_embedder)
    (data_dir / "gone.pdf").write_bytes(make_pdf_bytes("Chart notes."))
    index_directory(data_dir, store, MAX_CHARS)
    (data_dir / "gone.pdf").unlink()
    (data_dir / "broken.pdf").write_bytes(b"%PDF-1.4 not really a pdf")

    with pytest.raises(PdfReadError):
        index_directory(data_dir, store, MAX_CHARS)

    assert stored_texts(store) == ["Chart notes."]
