"""공시 원문을 목차 단위 조각으로 자르는 규칙. 네트워크도 DB도 쓰지 않는다."""
import io
import zipfile

import pytest

from app.qa.chunking import MAX_CHARS, Block, chunk_blocks, embedding_text, split_text
from app.qa.documents import parse_document, read_main_body
from app.sources.http import SourceError

SENTENCE = "회사는 임대수익을 안정적으로 확보하기 위해 우량 임차인과 장기 임대차계약을 체결하고 있습니다."


def paragraphs(count: int) -> str:
    return "".join(f"<P>{i}번 문단. {SENTENCE * 5}</P>\n" for i in range(count))


def rows(count: int) -> str:
    return "".join(f"<TR><TD>{i}번 은행</TD><TE>{1000 + i}</TE><TE>2027-0{i % 9 + 1}-15</TE></TR>\n" for i in range(count))


FIXTURE = f"""<?xml version="1.0" encoding="utf-8"?>
<DOCUMENT><BODY>
<COVER><COVER-TITLE>사 업 보 고 서</COVER-TITLE></COVER>
<SECTION-1><TITLE ATOC="Y">【 대표이사 등의 확인 】</TITLE><P>본 보고서의 기재내용에 기재사항의 누락이나 허위가 없음을 확인합니다. 대표이사 아무개.</P></SECTION-1>
<SECTION-1><TITLE ATOC="Y">II. 사업의 내용</TITLE>
<SECTION-2><TITLE ATOC="Y">1. 사업의 개요</TITLE>
{paragraphs(8)}
</SECTION-2>
<SECTION-2><TITLE ATOC="Y">2. 위험관리</TITLE><P>해당사항 없음</P></SECTION-2>
<SECTION-2><TITLE ATOC="Y">3. 자금조달</TITLE>
<P>차입 현황은 다음과 같다. {SENTENCE}</P>
<TABLE><COLGROUP><COL/><COL/><COL/></COLGROUP>
<THEAD><TR><TH>차입처</TH><TH>금액(백만원)</TH><TH>만기일</TH></TR></THEAD>
<TBODY>
{rows(40)}
</TBODY></TABLE>
<TITLE ATOC="N">참고사항</TITLE>
<P>{SENTENCE}</P>
</SECTION-2>
</SECTION-1>
</BODY></DOCUMENT>
"""


@pytest.fixture(scope="module")
def blocks():
    return parse_document(FIXTURE)


@pytest.fixture(scope="module")
def passages(blocks):
    return chunk_blocks(blocks)


def test_the_heading_path_follows_section_and_title_tags(blocks):
    paths = {b.path for b in blocks}
    assert ("II. 사업의 내용", "1. 사업의 개요") in paths
    assert ("II. 사업의 내용", "3. 자금조달") in paths
    # SECTION 없이 나온 TITLE은 그 목차 아래의 소제목이다
    assert ("II. 사업의 내용", "3. 자금조달", "참고사항") in paths


def test_the_section_is_the_path_joined_with_arrows(passages):
    sections = {p.section for p in passages}
    assert "II. 사업의 내용 > 1. 사업의 개요" in sections
    assert "II. 사업의 내용 > 3. 자금조달" in sections
    assert "II. 사업의 내용 > 3. 자금조달 > 참고사항" in sections


def test_boilerplate_confirmation_and_empty_answers_are_dropped(passages):
    joined = "\n".join(p.text for p in passages)
    assert "허위가 없음을 확인" not in joined
    assert not any("2. 위험관리" in (p.section or "") for p in passages)


def test_ordinals_are_sequential_and_the_result_is_deterministic(blocks, passages):
    assert [p.ordinal for p in passages] == list(range(len(passages)))
    assert chunk_blocks(parse_document(FIXTURE)) == passages


def test_paragraphs_under_one_heading_are_packed_up_to_the_limit(passages):
    overview = [p for p in passages if p.section == "II. 사업의 내용 > 1. 사업의 개요"]
    assert len(overview) >= 2, "문단 여덟 개는 한 조각에 담기지 않는다"
    assert all(len(p.text) <= MAX_CHARS * 5 // 4 for p in overview)
    assert all(len(p.text) >= MAX_CHARS * 2 // 3 for p in overview[:-1]), "앞 조각들은 한도 가까이 채운다"
    assert "0번 문단" in overview[0].text and "7번 문단" in overview[-1].text


def test_a_table_is_split_by_rows_and_the_header_row_is_repeated(passages):
    table = [p for p in passages if p.section == "II. 사업의 내용 > 3. 자금조달"]
    assert len(table) >= 2
    header = "차입처 | 금액(백만원) | 만기일"
    assert all(p.text.splitlines().count(header) == 1 for p in table), "나뉜 조각마다 머리글 행이 한 번씩 앞에 붙는다"
    assert table[1].text.splitlines()[0] == header
    # 행은 하나도 빠지거나 두 번 나오거나 잘리지 않는다
    body = [line for p in table for line in p.text.splitlines() if line.endswith("은행") is False and "번 은행" in line]
    expected = [f"{i}번 은행 | {1000 + i} | 2027-0{i % 9 + 1}-15" for i in range(40)]
    assert body == expected
    assert all(len(p.text) <= MAX_CHARS * 5 // 4 for p in table)


def test_a_short_tail_is_merged_into_the_previous_piece_instead_of_standing_alone(passages):
    table = [p for p in passages if p.section == "II. 사업의 내용 > 3. 자금조달"]
    assert all(len(p.text) >= 150 for p in table)


def test_tiny_pieces_are_dropped():
    blocks = [
        Block(("1. 개요",), "text", ("짧다",)),
        Block(("2. 내용",), "text", (SENTENCE,)),
    ]
    passages = chunk_blocks(blocks)
    assert [p.section for p in passages] == ["2. 내용"]
    assert passages[0].ordinal == 0


def test_a_piece_never_crosses_two_headings():
    blocks = [Block(("A",), "text", (SENTENCE,)), Block(("B",), "text", (SENTENCE,))]
    assert [p.section for p in chunk_blocks(blocks)] == ["A", "B"]


def test_a_long_header_is_not_repeated_so_that_it_does_not_crowd_the_body():
    header = "머리글 " * 120
    lines = (header,) + tuple(f"행{i} | " + "값" * 120 for i in range(12))
    passages = chunk_blocks([Block(("표",), "table", lines, header_rows=1)])
    assert len(passages) >= 2
    assert sum(p.text.count(header) for p in passages) == 1


def test_a_row_is_kept_whole_even_when_it_alone_exceeds_the_limit():
    row = "긴 행 | " + "가" * 1200
    passages = chunk_blocks([Block(("표",), "table", ("머리 | 값", row), header_rows=1)])
    assert any(row in p.text for p in passages)


def test_a_narrative_cell_longer_than_the_row_limit_is_split_at_sentences():
    narrative = "항목 | " + " ".join(f"{i}번째 문장은 이렇게 이어진다." + "가" * 150 + "." for i in range(30))
    passages = chunk_blocks([Block(("표",), "table", (narrative,))])
    assert len(passages) > 3
    assert all(len(p.text) <= MAX_CHARS for p in passages)


def test_split_text_cuts_at_sentence_boundaries_then_whitespace():
    text = " ".join(f"{i}번 문장입니다." for i in range(100))
    pieces = split_text(text, 120)
    assert all(len(p) <= 120 for p in pieces)
    assert all(p.endswith("입니다.") for p in pieces)
    assert " ".join(pieces) == text
    no_period = " ".join(["단어"] * 200)
    assert all(len(p) <= 100 for p in split_text(no_period, 100))
    assert split_text("가" * 250, 100) == ["가" * 100, "가" * 100, "가" * 50]


def test_decimal_points_and_item_numbers_are_not_sentence_ends():
    text = "금리는 3.67% 이고 1. 차입금액 2. 차입기관 순서로 적는다. " * 8
    assert all(not p.endswith(("3.", "1.", "2.")) for p in split_text(text, 80))


def test_exchange_form_html_becomes_a_table_with_numbered_headings():
    html = """<html><head><STYLE>.x { color: red }</STYLE><title>회사/서식/(2026.10.15)</title></head><body>
<div><span>정정신고(보고)</span>
<table><tr><td><span>정정일자</span></td><td><span>2026-10-15</span></td></tr></table>
<table>
<tr><td colspan="2"><span>4. 정정사항</span></td></tr>
<tr><td><span>정정항목</span></td><td><span>정정후</span></td></tr>
<tr><td><span>발행금리</span></td><td><span>제10-1회: 4.640% <br> 제10-2회: 4.844%</span></td></tr>
</table></div></body></html>"""
    blocks = parse_document(html)
    assert "color: red" not in "".join(line for b in blocks for line in b.lines)
    assert blocks[0].kind == "text" and blocks[0].lines == ("정정신고(보고)",)
    last = blocks[-1]
    assert last.path == ("4. 정정사항",)
    assert last.lines == ("정정항목 | 정정후", "발행금리 | 제10-1회: 4.640% 제10-2회: 4.844%")


def test_empty_cells_and_blank_rows_are_skipped_and_entities_decoded():
    xml = "<SECTION-1><TITLE>I. 개요</TITLE><TABLE><TBODY><TR><TD>가&amp;나</TD><TD> </TD><TE>10&lt;20</TE></TR><TR><TD></TD></TR></TBODY></TABLE></SECTION-1>"
    blocks = parse_document(xml)
    assert blocks == [Block(("I. 개요",), "table", ("가&나 | 10<20",), 0)]


def test_embedding_text_puts_report_name_and_section_before_the_text():
    assert embedding_text("롯데리츠 사업보고서", "II. 사업의 내용 > 3. 자금조달", "본문") == "롯데리츠 사업보고서 > II. 사업의 내용 > 3. 자금조달\n본문"
    assert embedding_text("롯데리츠 자금차입", None, "본문") == "롯데리츠 자금차입\n본문"


def _zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_the_main_body_is_the_file_named_after_the_receipt_number_not_the_first_file():
    raw = _zip({"20260921000222_00760.xml": "감사보고서".encode(), "20260921000222.xml": "본문 사업보고서".encode()})
    assert read_main_body(raw, "20260921000222") == "본문 사업보고서"


def test_the_main_body_falls_back_to_cp949_and_to_the_largest_file():
    raw = _zip({"a.xml": b"x", "b.xml": "한글 본문입니다".encode("cp949")})
    assert read_main_body(raw, "99999999999999") == "한글 본문입니다"


def test_an_error_response_instead_of_a_zip_raises_source_error():
    with pytest.raises(SourceError, match="일일 한도"):
        read_main_body('{"status":"020","message":"일일 한도"}'.encode(), "20260921000222")


def test_low_value_sections_are_skipped_by_default_but_can_be_kept():
    blocks = [
        Block(("III. 재무에 관한 사항", "4-4. 현금흐름표"), "text", (SENTENCE,)),
        Block(("VI. 이사회 등 회사의 기관에 관한 사항", "1. 이사회에 관한 사항"), "text", (SENTENCE,)),
        Block(("III. 재무에 관한 사항", "9. 차입금및사채"), "text", (SENTENCE,)),
    ]
    assert [p.section for p in chunk_blocks(blocks)] == ["III. 재무에 관한 사항 > 9. 차입금및사채"]
    assert len(chunk_blocks(blocks, skip_titles=())) == 3
