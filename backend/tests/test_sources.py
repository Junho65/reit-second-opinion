"""외부 자료 읽기(ECOS, 주식시세, OpenDART)와 키 읽기. 네트워크 없이 가짜 응답으로 확인한다."""
import io
import json
import urllib.error
import zipfile
from datetime import date

import pytest

from app.config import MissingKey, get_key, read_env_file
from app.sources import datago, ecos, opendart, overseas
from app.sources import http
from app.sources.http import SourceError


def responder(payload):
    """어떤 주소로 불러도 payload를 돌려주는 가짜 fetch. 불린 주소와 쿼리를 calls에 남긴다."""
    calls = []

    def fetcher(url, params):
        calls.append((url, dict(params)))
        return payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")

    fetcher.calls = calls
    return fetcher


# --- 키 읽기 --------------------------------------------------------------------------------------------


def test_env_file_is_parsed_with_quotes_comments_and_export(tmp_path):
    path = tmp_path / ".env"
    path.write_text("# 주석\nA=1\nexport B='two words'\nC=\"3\"\n\nD=\n", encoding="utf-8")
    assert read_env_file(path) == {"A": "1", "B": "two words", "C": "3", "D": ""}


def test_get_key_prefers_the_environment_and_reports_a_missing_key(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("SOME_TEST_KEY=from-file\n", encoding="utf-8")
    monkeypatch.delenv("SOME_TEST_KEY", raising=False)
    assert get_key("SOME_TEST_KEY", env_file=path) == "from-file"
    monkeypatch.setenv("SOME_TEST_KEY", "from-env")
    assert get_key("SOME_TEST_KEY", env_file=path) == "from-env"
    with pytest.raises(MissingKey, match="NOPE_KEY"):
        get_key("NOPE_KEY", env_file=path)


# --- 호출 공통 ------------------------------------------------------------------------------------------


def test_fetch_retries_transient_errors_and_never_leaks_the_url(monkeypatch):
    monkeypatch.setattr(http.time, "sleep", lambda _: None)
    attempts = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"ok"

    def flaky(request, timeout):
        attempts.append(request.full_url)
        if len(attempts) < 3:
            raise urllib.error.HTTPError(request.full_url, 504, "Gateway Timeout", None, None)
        return Response()

    monkeypatch.setattr(http.urllib.request, "urlopen", flaky)
    assert http.fetch("https://example.test/api", {"serviceKey": "SECRET"}) == b"ok"
    assert len(attempts) == 3

    def always_down(request, timeout):
        raise urllib.error.URLError("boom " + request.full_url)

    monkeypatch.setattr(http.urllib.request, "urlopen", always_down)
    with pytest.raises(SourceError) as error:
        http.fetch("https://example.test/api", {"serviceKey": "SECRET"})
    assert "SECRET" not in str(error.value) and "example.test" in str(error.value)


def test_fetch_sends_a_generic_user_agent_and_reports_the_http_status(monkeypatch):
    seen = []

    def not_found(request, timeout):
        seen.append(request.get_header("User-agent"))
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(http.urllib.request, "urlopen", not_found)
    with pytest.raises(SourceError) as error:
        http.fetch("https://example.test/api")
    assert seen == [http.USER_AGENT] and "@" not in http.USER_AGENT  # 연락처 같은 개인 정보는 싣지 않는다
    assert error.value.status == 404


# --- ECOS -----------------------------------------------------------------------------------------------


def test_ecos_daily_rates_parses_rows_and_skips_blank_values():
    body = {"StatisticSearch": {"row": [
        {"TIME": "20261102", "DATA_VALUE": "3.34"},
        {"TIME": "20261103", "DATA_VALUE": ""},
        {"TIME": "20261104", "DATA_VALUE": "3.35"},
    ]}}
    fetcher = responder(body)
    rows = ecos.daily_rates("CD_91D", date(2026, 11, 1), date(2026, 11, 5), key="K", fetcher=fetcher)
    assert rows == [(date(2026, 11, 2), 3.34), (date(2026, 11, 4), 3.35)]
    url = fetcher.calls[0][0]
    assert "/K/json/kr/" in url and "817Y002/D/20261101/20261105/010502000" in url


def test_ecos_daily_fx_reads_the_exchange_rate_table():
    body = {"StatisticSearch": {"row": [{"TIME": "20261112", "DATA_VALUE": "1336.7"}, {"TIME": "20261113", "DATA_VALUE": "1332.4"}]}}
    fetcher = responder(body)
    rows = ecos.daily_fx("USD", date(2026, 11, 10), date(2026, 11, 13), key="K", fetcher=fetcher)
    assert rows == [(date(2026, 11, 12), 1336.7), (date(2026, 11, 13), 1332.4)]
    assert "731Y001/D/20261110/20261113/0000001" in fetcher.calls[0][0]
    ecos.daily_fx("EUR", date(2026, 11, 10), date(2026, 11, 13), key="K", fetcher=fetcher)
    ecos.daily_fx("GBP", date(2026, 11, 10), date(2026, 11, 13), key="K", fetcher=fetcher)
    assert [call[0].rsplit("/", 1)[1] for call in fetcher.calls] == ["0000001", "0000003", "0000012"]


# --- 해외 기준금리 ---------------------------------------------------------------------------------------------


def test_sofr_is_read_in_date_order_and_skips_blanks_and_other_types():
    body = {"refRates": [
        {"effectiveDate": "2026-11-12", "type": "SOFR", "percentRate": 3.90},
        {"effectiveDate": "2026-11-10", "type": "SOFR", "percentRate": 3.89},
        {"effectiveDate": "2026-11-09", "type": "SOFR", "percentRate": None},
        {"effectiveDate": "2026-11-09", "type": "OTHER", "percentRate": 1.0},
    ]}
    fetcher = responder(body)
    assert overseas.sofr(date(2026, 11, 9), date(2026, 11, 13), fetcher=fetcher) == [(date(2026, 11, 10), 3.89), (date(2026, 11, 12), 3.90)]
    assert fetcher.calls[0] == (overseas.NYFED_URL, {"startDate": "2026-11-09", "endDate": "2026-11-13"})
    with pytest.raises(SourceError, match="응답 형식"):
        overseas.sofr(date(2026, 11, 9), date(2026, 11, 13), fetcher=responder({"unexpected": []}))


def test_euribor_monthly_averages_are_dated_on_the_last_day_of_the_month():
    csv = (b"KEY,FREQ,TIME_PERIOD,OBS_VALUE\n"
           b"FM.M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA,M,2024-02,3.9\n"
           b"FM.M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA,M,2026-10,2.6346818\n"
           b"FM.M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA,M,2026-11,\n")
    fetcher = responder(csv)
    rows = overseas.euribor_3m(date(2024, 1, 15), date(2026, 11, 14), fetcher=fetcher)
    assert rows == [(date(2024, 2, 29), 3.9), (date(2026, 10, 31), 2.6346818)]  # 윤년 2월 말일, 값이 빈 달은 빠진다
    assert fetcher.calls[0][1]["startPeriod"] == "2024-01" and fetcher.calls[0][1]["endPeriod"] == "2026-11"


def test_euribor_without_data_is_empty_and_a_changed_format_is_reported():
    assert overseas.euribor_3m(date(2026, 12, 1), date(2026, 12, 31), fetcher=responder(b"")) == []  # 값이 없는 기간은 빈 응답

    def not_found(url, params):
        raise SourceError("data-api.ecb.europa.eu 응답 오류 404", 404)

    assert overseas.euribor_3m(date(2026, 12, 1), date(2026, 12, 31), fetcher=not_found) == []

    def forbidden(url, params):
        raise SourceError("data-api.ecb.europa.eu 응답 오류 403", 403)

    with pytest.raises(SourceError, match="403"):
        overseas.euribor_3m(date(2026, 1, 1), date(2026, 2, 1), fetcher=forbidden)
    with pytest.raises(SourceError, match="응답 형식"):
        overseas.euribor_3m(date(2026, 1, 1), date(2026, 2, 1), fetcher=responder(b"<html>Access Denied</html>"))


def test_sonia_is_read_from_the_boe_csv_with_english_month_names():
    fetcher = responder(b"DATE,IUDSOIA\n03 Nov 2026,3.7342\n04 Nov 2026,3.7335\n05 Dec 2025,\n")
    rows = overseas.sonia(date(2026, 11, 3), date(2026, 11, 4), fetcher=fetcher)
    assert rows == [(date(2026, 11, 3), 3.7342), (date(2026, 11, 4), 3.7335)]
    params = fetcher.calls[0][1]
    assert (params["Datefrom"], params["Dateto"], params["SeriesCodes"]) == ("03/Nov/2026", "04/Nov/2026", "IUDSOIA")
    assert overseas.sonia(date(2026, 11, 3), date(2026, 11, 4), fetcher=responder(b"DATE,IUDSOIA\n")) == []
    with pytest.raises(SourceError, match="응답 형식"):
        overseas.sonia(date(2026, 11, 3), date(2026, 11, 4), fetcher=responder(b"<HTML>Access Denied</HTML>"))
    with pytest.raises(SourceError, match="읽지 못했다"):
        overseas.sonia(date(2026, 11, 3), date(2026, 11, 4), fetcher=responder(b"DATE,IUDSOIA\n03 Nox 2026,3.7\n"))


def test_ecos_no_data_is_empty_but_other_errors_raise():
    assert ecos.daily_rates("KTB_3Y", date(2026, 1, 1), date(2026, 1, 2), key="K",
                            fetcher=responder({"RESULT": {"CODE": "INFO-200", "MESSAGE": "없음"}})) == []
    with pytest.raises(SourceError, match="INFO-100"):
        ecos.daily_rates("KTB_3Y", date(2026, 1, 1), date(2026, 1, 2), key="K",
                         fetcher=responder({"RESULT": {"CODE": "INFO-100", "MESSAGE": "인증키가 유효하지 않습니다"}}))


# --- 주식시세 -------------------------------------------------------------------------------------------


def quote_body(items):
    return {"response": {"header": {"resultCode": "00", "resultMsg": "NORMAL SERVICE."}, "body": {"items": items}}}


def row(day, code="451800", close="4805", shares="179600000"):
    return {"basDt": day, "srtnCd": code, "itmsNm": "한화리츠", "clpr": close, "lstgStCnt": shares}


def test_latest_quote_takes_the_newest_row_of_the_exact_code():
    items = {"item": [row("20261103", close="4725"), row("20261104"), row("20261104", code="4518000", close="1")]}
    quote = datago.latest_quote("451800", date(2026, 11, 5), key="K", fetcher=responder(quote_body(items)))
    assert (quote.as_of, quote.close, quote.listed_shares) == (date(2026, 11, 4), 4805.0, 179600000)


def test_latest_quote_handles_a_single_item_and_no_items():
    one = datago.latest_quote("451800", date(2026, 11, 5), key="K", fetcher=responder(quote_body({"item": row("20261104")})))
    assert one.close == 4805.0
    assert datago.latest_quote("451800", date(2026, 11, 5), key="K", fetcher=responder(quote_body(""))) is None


def test_latest_quote_raises_on_an_error_code():
    body = {"response": {"header": {"resultCode": "30", "resultMsg": "SERVICE KEY IS NOT REGISTERED"}, "body": {}}}
    with pytest.raises(SourceError, match="30"):
        datago.latest_quote("451800", date(2026, 11, 5), key="K", fetcher=responder(body))


# --- OpenDART -------------------------------------------------------------------------------------------


def test_corp_codes_maps_stock_code_to_corp_code_for_listed_companies():
    xml = (
        "<result>"
        "<list><corp_code>01669226</corp_code><corp_name>한화리츠</corp_name><stock_code>451800</stock_code></list>"
        "<list><corp_code>00000001</corp_code><corp_name>비상장</corp_name><stock_code> </stock_code></list>"
        "</result>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("CORPCODE.xml", xml)
    assert opendart.corp_codes(key="K", fetcher=responder(buffer.getvalue())) == {"451800": "01669226"}


def test_corp_codes_reports_a_bad_key_instead_of_a_zip_error():
    with pytest.raises(SourceError, match="고유번호"):
        opendart.corp_codes(key="K", fetcher=responder(b'{"status":"010"}'))


def zipped_xml(body: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("20200101000001.xml", body)
    return buffer.getvalue()


XML_HEAD = '<?xml version="1.0" encoding="utf-8"?><DOCUMENT><BODY>'


def test_document_lines_reads_utf8_and_cp949_filings():
    # 2021년 이전 공시 일부는 머리에는 utf-8이라 적혀 있어도 본문 바이트는 cp949다.
    xml = XML_HEAD + "<P>이지스200호를 87.7% 보유</P><TABLE><TR><TD>가</TD><TD>38.34</TD></TR></TABLE></BODY></DOCUMENT>"
    for encoding in ("utf-8", "cp949"):
        lines = opendart.document_lines("20200101000001", key="K", fetcher=responder(zipped_xml(xml.encode(encoding))))
        assert "이지스200호를 87.7% 보유" in lines
        assert "가 | 38.34 |" in lines


def test_filing_lines_joins_the_body_and_its_attached_audit_reports():
    """정기보고서의 차입금 주석은 첨부 감사보고서(zip의 두 번째 이후 파일)에만 있는 경우가 많다. document_lines는 본문만 읽는다."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("20260101000001.xml", (XML_HEAD + "<P>사업보고서 본문</P></BODY></DOCUMENT>").encode("utf-8"))
        archive.writestr("20260101000001_00760.xml", (XML_HEAD + "<P>감사보고서 차입금</P></BODY></DOCUMENT>").encode("cp949"))
    fetcher = responder(buffer.getvalue())
    assert opendart.filing_lines("20260101000001", key="K", fetcher=fetcher) == ["사업보고서 본문", "감사보고서 차입금"]
    assert opendart.document_lines("20260101000001", key="K", fetcher=fetcher) == ["사업보고서 본문"]


def test_an_empty_or_broken_archive_is_a_source_error():
    empty = io.BytesIO()
    zipfile.ZipFile(empty, "w").close()
    for payload in (empty.getvalue(), b'{"status": "014", "message": "file not found"}'):
        with pytest.raises(SourceError):
            opendart.filing_lines("20260101000001", key="K", fetcher=responder(payload))


def alot(se, kind, value, day):
    return {"se": se, "stock_knd": kind, "thstrm": value, "stlm_dt": day}


def test_dividends_prefer_common_stock_and_skip_preferred():
    rows = [
        alot("주당 현금배당금(원)", "보통주", "182", "2026-03-31"),
        alot("주당 현금배당금(원)", "종류주", "411", "2026-03-31"),
        alot("주당 현금배당금(원)", "우선주", "999", "2025-09-30"),
        alot("주당 현금배당금(원)", "보통주", "1,179", "2025-09-30"),
        alot("현금배당금총액(백만원)", "-", "5,530", "2026-03-31"),
    ]
    assert opendart.dividends_per_share(rows) == {date(2026, 3, 31): 182.0, date(2025, 9, 30): 1179.0}


def test_dividends_use_the_dash_row_when_no_common_row_exists_and_keep_missing_as_none():
    rows = [
        alot("주당 현금배당금(원)", "-", "837", "2026-05-31"),
        alot("주당 현금배당금(원)", "-", "-", "2026-05-31"),
        alot("주당 현금배당금(원)", "보통주", "-", "2026-06-30"),
        alot("주당 현금배당금(원)", "-", "-", "2026-06-30"),
    ]
    assert opendart.dividends_per_share(rows) == {date(2026, 5, 31): 837.0, date(2026, 6, 30): None}


@pytest.mark.parametrize(
    "newer, older, periods",
    [(date(2026, 6, 30), date(2026, 3, 31), 4), (date(2026, 6, 30), date(2025, 12, 31), 2), (date(2025, 12, 31), date(2024, 12, 31), 1)],
)
def test_dividend_periods_come_from_the_gap_between_settlement_dates(newer, older, periods):
    assert opendart.periods_between(newer, older) == periods


def test_latest_dividend_looks_back_until_two_settlement_dates_are_known():
    by_year = {
        2026: [alot("주당 현금배당금(원)", "보통주", "135", "2026-04-30")],
        2025: [alot("주당 현금배당금(원)", "보통주", "135", "2025-10-31"), alot("주당 현금배당금(원)", "보통주", "135", "2025-04-30")],
    }

    def fetcher(url, params):
        return json.dumps({"status": "000", "list": by_year.get(params["bsns_year"], [])}).encode()

    info = opendart.latest_dividend("01669226", 2026, key="K", fetcher=fetcher)
    assert (info.period_end, info.dps, info.periods_per_year) == (date(2026, 4, 30), 135.0, 2)


def test_latest_dividend_is_none_without_any_disclosure():
    assert opendart.latest_dividend("01", 2026, key="K", fetcher=responder({"status": "013", "message": "조회된 데이터가 없습니다."})) is None
