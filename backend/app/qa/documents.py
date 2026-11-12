"""OpenDART 공시 원문을 받아 목차 구조를 지킨 Block 목록으로 바꾼다.

document_lines(app.sources.opendart)는 글을 한 줄씩만 남겨 목차를 잃고, 압축 파일 안의 첫 파일을 읽는다. 사업보고서는 첫 파일이
감사보고서 첨부라서 본문을 놓친다. 여기서는 접수번호와 이름이 같은 본문 파일을 골라 SECTION-1/2/3과 TITLE로 목차 경로를 세우고,
표(TABLE)는 행마다 ' | '로 이은 줄로, 문단(P)은 한 줄로 만든다. 거래소 공시 서식(HTML)도 같은 길로 읽는다(서식에는 SECTION이 없다).
"""
from __future__ import annotations

import html
import io
import json
import re
import zipfile

from app.config import get_key
from app.qa.chunking import Block
from app.sources.http import Fetch, SourceError, fetch

DOCUMENT_URL = "https://opendart.fss.or.kr/api/document.xml"

_STRIP = re.compile(r"<!--.*?-->|<\?.*?\?>|<(STYLE|SCRIPT|HEAD)\b.*?</\1\s*>", re.S | re.I)
_TAG = re.compile(r"<(/?)([A-Za-z][A-Za-z0-9-]*)([^<>]*)>")
_CELLS = frozenset({"td", "th", "te", "tu"})
_NUMBERED = re.compile(r"^\d+\.\s*\S")


def read_main_body(archive_bytes: bytes, rcept_no: str) -> str:
    """document.xml 응답(zip)에서 본문 파일을 골라 글로 바꾼다. 접수번호와 이름이 같은 파일이 본문이고 나머지는 첨부(감사보고서 등)다."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(archive_bytes))
        names = archive.namelist()
        if not names:
            raise IndexError
        main = next((n for n in names if n.rsplit("/", 1)[-1].lower() == f"{rcept_no}.xml"), None)
        if main is None:
            main = max(names, key=lambda n: archive.getinfo(n).file_size)
        body = archive.read(main)
    except (zipfile.BadZipFile, IndexError):
        try:
            message = json.loads(archive_bytes).get("message", "")
        except ValueError:
            message = ""
        raise SourceError(f"OpenDART 원문을 받지 못했다 {message}".strip()) from None
    try:
        return body.decode("utf-8")
    except UnicodeDecodeError:
        # 2021년 이전 공시 일부는 머리에 utf-8이라 적혀 있어도 실제로는 cp949다.
        return body.decode("cp949", "ignore")


def fetch_document(rcept_no: str, *, key: str | None = None, fetcher: Fetch = fetch) -> str:
    raw = fetcher(DOCUMENT_URL, {"crtfc_key": key or get_key("OPENDART_API_KEY"), "rcept_no": rcept_no})
    return read_main_body(raw, rcept_no)


def _clean(text: str) -> str:
    return " ".join(html.unescape(text).split())


class _Parser:
    def __init__(self, has_sections: bool):
        self.blocks: list[Block] = []
        self.has_sections = has_sections
        self.sections: list[tuple[int, str]] = []  # (SECTION 단계, 제목)
        self.subs: list[str] = []  # 현재 SECTION 안에서 TITLE로 나온 소제목
        self.pending_section = False  # 방금 SECTION이 열려 첫 TITLE이 그 제목이다
        self.title: list[str] | None = None
        self.loose: list[str] = []  # 문단·표 바깥의 글
        self.table_depth = 0
        self.rows: list[list[str]] = []
        self.header_rows = 0
        self.in_head = False
        self.row_is_header = False
        self.cell: list[str] | None = None
        self.row: list[str] = []
        self.paragraph: list[str] | None = None

    # --- 목차 경로 -----------------------------------------------------------------
    @property
    def path(self) -> tuple[str, ...]:
        return tuple(title for _, title in self.sections if title) + tuple(self.subs)

    def open_section(self, level: int) -> None:
        self.flush_text()
        while self.sections and self.sections[-1][0] >= level:
            self.sections.pop()
        self.subs = []
        self.sections.append((level, ""))
        self.pending_section = True

    def close_section(self, level: int) -> None:
        self.flush_text()
        while self.sections and self.sections[-1][0] >= level:
            self.sections.pop()
        self.subs = []
        self.pending_section = False

    def set_title(self, text: str) -> None:
        if not text:
            return
        if self.pending_section and self.sections:
            self.sections[-1] = (self.sections[-1][0], text)
            self.subs = []
        else:
            self.subs = [text]  # 같은 단계의 소제목은 앞의 것을 대신한다
        self.pending_section = False

    # --- 블록 만들기 ---------------------------------------------------------------
    def flush_text(self) -> None:
        text = _clean("".join(self.loose))
        self.loose = []
        if text:
            self.blocks.append(Block(self.path, "text", (text,)))

    def finish_table(self) -> None:
        rows, header_rows = self.rows, self.header_rows
        self.rows, self.header_rows = [], 0
        lines: list[str] = []
        start = 0  # 서식의 번호 붙은 제목 행에서 표를 나눌 때 현재 조각의 시작

        def emit(upto: int) -> None:
            nonlocal start
            part = lines[start:upto]
            if part:
                self.blocks.append(Block(self.path, "table", tuple(part), max(0, min(header_rows - start, len(part)))))
            start = upto

        for row in rows:
            cells = [c for c in row if c]
            if not cells:
                continue
            if not self.has_sections and len(cells) == 1 and len(cells[0]) <= 40 and _NUMBERED.match(cells[0]):
                emit(len(lines))  # 서식의 "4. 정정사항" 같은 한 칸짜리 번호 행은 제목으로 본다
                self.subs = [cells[0]]
                continue
            lines.append(" | ".join(cells))
        emit(len(lines))

    # --- 이벤트 -------------------------------------------------------------------
    def text(self, raw: str) -> None:
        if self.cell is not None:
            self.cell.append(raw)
        elif self.title is not None:
            self.title.append(raw)
        elif self.paragraph is not None:
            self.paragraph.append(raw)
        elif self.table_depth == 0:
            self.loose.append(raw)

    def start(self, name: str, attrs: str) -> None:
        if name.startswith("section-") and name[8:].isdigit():
            self.open_section(int(name[8:]))
        elif name == "title":
            self.flush_text()
            self.title = []
        elif name == "table":
            if self.table_depth == 0:
                self.flush_text()
            self.table_depth += 1
        elif name == "thead":
            self.in_head = True
        elif name == "tr" and self.table_depth == 1:
            self.row = []
            self.row_is_header = self.in_head
        elif name in _CELLS and self.table_depth == 1:
            self.cell = []
        elif name == "p" and self.table_depth == 0 and self.title is None:
            self.flush_text()
            self.paragraph = []
        elif name == "br":
            self.text(" ")
            if self.table_depth == 0 and self.cell is None and self.title is None and self.paragraph is None:
                self.flush_text()

    def end(self, name: str) -> None:
        if name.startswith("section-") and name[8:].isdigit():
            self.close_section(int(name[8:]))
        elif name == "title" and self.title is not None:
            self.set_title(_clean("".join(self.title)))
            self.title = None
        elif name == "table" and self.table_depth > 0:
            self.table_depth -= 1
            if self.table_depth == 0:
                self.finish_table()
                self.in_head = False
        elif name == "thead":
            self.in_head = False
        elif name == "tr" and self.table_depth == 1:
            self.rows.append(self.row)
            if self.row_is_header and len(self.rows) == self.header_rows + 1:
                self.header_rows += 1
            self.row = []
        elif name in _CELLS and self.table_depth == 1 and self.cell is not None:
            self.row.append(_clean("".join(self.cell)))
            self.cell = None
        elif name == "p" and self.paragraph is not None:
            text = _clean("".join(self.paragraph))
            self.paragraph = None
            if text:
                self.blocks.append(Block(self.path, "text", (text,)))
        elif name in ("div", "li") and self.table_depth == 0 and self.paragraph is None:
            self.flush_text()


def parse_document(xml: str) -> list[Block]:
    """공시 본문(DART XML 또는 거래소 서식 HTML)을 Block 목록으로 바꾼다. 순서는 원문과 같다."""
    xml = _STRIP.sub("", xml)
    parser = _Parser(has_sections=re.search(r"<SECTION-\d", xml, re.I) is not None)
    position = 0
    for match in _TAG.finditer(xml):
        if match.start() > position:
            parser.text(xml[position : match.start()])
        position = match.end()
        closing, name = match.group(1), match.group(2).lower()
        if closing:
            parser.end(name)
        else:
            parser.start(name, match.group(3))
            if match.group(3).rstrip().endswith("/"):  # <br/> 같은 빈 태그
                parser.end(name)
    if position < len(xml):
        parser.text(xml[position:])
    parser.flush_text()
    return parser.blocks
