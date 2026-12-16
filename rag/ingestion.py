"""Chargement des documents (PDF / TXT / DOCX / archives) et découpage en chunks."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .text_utils import fix_reversed_arabic, split_sentences, strip_repeated_lines, unwrap_lines

SUPPORTED = {".pdf", ".txt", ".md", ".docx"}


@dataclass
class Doc:
    corpus: str
    source: str                      # nom du fichier
    path: str
    pages: list = field(default_factory=list)   # [(n°page, texte)]
    ref: str = ""                    # en-tête de la décision (n°, date, dossier)


@dataclass
class Chunk:
    id: int
    corpus: str
    source: str
    page: int
    text: str
    ref: str = ""

    @property
    def index_text(self) -> str:
        """Texte indexé (dense + TF-IDF) : l'en-tête de la décision est ajouté aux chunks qui ne le contiennent pas,
        pour que « القرار رقم 270 » retrouve tous les passages de cette décision."""
        if not self.ref or self.text.startswith(self.ref[:25]):
            return self.text
        return f"{self.ref}\n{self.text}"


# ---------------------------------------------------------------------------------
def extract_archives(root: Path, work_dir: Path, depth: int = 2) -> list[Path]:
    """Décompresse les .zip / .rar de `root` dans `work_dir` (dossier inscriptible : /kaggle/input est en
    lecture seule). Retourne la liste des dossiers extraits (à scanner en plus de `root`)."""
    outs: list[Path] = []
    if depth <= 0:
        return outs
    for arc in sorted(list(root.rglob("*.zip")) + list(root.rglob("*.rar"))):
        out = work_dir / f"{arc.stem}_{hashlib.md5(str(arc).encode()).hexdigest()[:6]}"
        try:
            if not out.exists():
                out.mkdir(parents=True, exist_ok=True)
                if arc.suffix.lower() == ".zip":
                    with zipfile.ZipFile(arc) as z:
                        z.extractall(out)
                else:
                    for cmd in (["unrar", "x", "-o+", str(arc), str(out) + "/"],
                                ["7z", "x", "-y", f"-o{out}", str(arc)],
                                ["bsdtar", "-xf", str(arc), "-C", str(out)]):
                        if shutil.which(cmd[0]):
                            subprocess.run(cmd, check=True, capture_output=True)
                            break
                    else:
                        print(f"[ingestion] Impossible d'extraire {arc.name} : installez unrar ou p7zip-full.")
                        continue
            outs.append(out)
            outs += extract_archives(out, work_dir, depth - 1)      # archives imbriquées
        except Exception as e:  # noqa: BLE001
            print(f"[ingestion] Échec d'extraction de {arc.name}: {e}")
    return outs


def _read_pdf(path: Path) -> list[tuple[int, str]]:
    """Essaie pypdfium2, puis pdfplumber, puis pypdf ; garde le 1er résultat avec du texte."""
    def pdfium():
        import pypdfium2 as pdfium_
        pdf = pdfium_.PdfDocument(str(path))
        res = []
        for i in range(len(pdf)):
            tp = pdf[i].get_textpage()
            res.append((i + 1, tp.get_text_range() or ""))
        return res

    def plumber():
        import pdfplumber
        with pdfplumber.open(str(path)) as pdf:
            return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(pdf.pages)]

    def pypdf_():
        from pypdf import PdfReader
        return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(PdfReader(str(path)).pages)]

    for fn in (pdfium, plumber, pypdf_):
        try:
            pages = fn()
            if sum(len(t.strip()) for _, t in pages) > 50:
                return pages
        except Exception:  # noqa: BLE001
            continue
    print(f"[ingestion] Aucun texte extrait de {path.name} (PDF scanné ? un OCR serait nécessaire).")
    return []


def _read_docx(path: Path) -> list[tuple[int, str]]:
    try:
        import docx
        d = docx.Document(str(path))
        return [(1, "\n".join(p.text for p in d.paragraphs))]
    except Exception as e:  # noqa: BLE001
        print(f"[ingestion] DOCX illisible {path.name}: {e}")
        return []


def _read_text(path: Path) -> list[tuple[int, str]]:
    for enc in ("utf-8", "utf-8-sig", "cp1256", "latin-1"):
        try:
            return [(1, path.read_text(encoding=enc))]
        except Exception:  # noqa: BLE001
            continue
    return []


def read_file(path: Path) -> list[tuple[int, str]]:
    ext = path.suffix.lower()
    pages = _read_pdf(path) if ext == ".pdf" else _read_docx(path) if ext == ".docx" else _read_text(path)
    pages = [(n, fix_reversed_arabic(t)) for n, t in pages]
    pages = strip_repeated_lines(pages)
    return [(n, unwrap_lines(t)) for n, t in pages]


def load_corpora(corpora: dict, work_dir: str = "./work/_extracted") -> list[Doc]:
    docs: list[Doc] = []
    for name, folder in corpora.items():
        root = Path(folder)
        if not root.exists():
            print(f"[ingestion] Dossier introuvable pour « {name} » : {folder}")
            continue
        roots = [root] + extract_archives(root, Path(work_dir))
        seen: set[Path] = set()
        for r in roots:
            for f in sorted(p for p in r.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED):
                key = f.resolve()
                if key in seen:
                    continue
                seen.add(key)
                pages = read_file(f)
                if any(t.strip() for _, t in pages):
                    first = [l for l in pages[0][1].split("\n") if l.strip()][:4]
                    docs.append(Doc(corpus=name, source=f"{root.name}/{f.name}", path=str(f), pages=pages,
                                    ref=" | ".join(first)[:220]))
    return docs


# ---------------------------------------------------------------------------------
def _hard_split(s: str, size: int) -> list[str]:
    if len(s) <= size:
        return [s]
    parts, cur = [], ""
    for w in s.split():
        if len(cur) + len(w) + 1 > size and cur:
            parts.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        parts.append(cur)
    return parts


def chunk_document(doc: Doc, size: int, overlap: int, min_chars: int, start_id: int = 0) -> list[Chunk]:
    """Découpage par phrases (ponctuation arabe incluse) avec recouvrement ; la page = page du 1er mot."""
    sents: list[tuple[int, str]] = []
    for page, text in doc.pages:
        for s in split_sentences(text):
            for piece in _hard_split(s, size):
                sents.append((page, piece))

    groups: list[list[tuple[int, str]]] = []
    cur: list[tuple[int, str]] = []
    cur_len = 0
    for page, s in sents:
        if cur and cur_len + len(s) + 1 > size:
            groups.append(cur)
            keep, l = [], 0
            for p, t in reversed(cur):
                if l + len(t) > overlap:
                    break
                keep.insert(0, (p, t))
                l += len(t) + 1
            cur, cur_len = keep, l
        cur.append((page, s))
        cur_len += len(s) + 1
    if cur:
        groups.append(cur)

    chunks = []
    for g in groups:
        text = " ".join(t for _, t in g).strip()
        if len(text) < min_chars and len(groups) > 1:
            continue
        chunks.append(Chunk(id=start_id + len(chunks), corpus=doc.corpus, source=doc.source,
                            page=g[0][0], text=text, ref=doc.ref))
    return chunks
