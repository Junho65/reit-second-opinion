"""공시에 적힌 회사 이름을 한 점으로 합치는 규칙. 표의 칸마다 줄바꿈과 (주)가 제각각이라 같은 회사가 둘로 갈라지기 쉽다."""
from __future__ import annotations

import re

DART_VIEW = "https://dart.fss.or.kr/dsaf001/main.do?rcpNo={}"

_MARKER = re.compile(r"\((?:\*+|주\d*|\d+)\)\s*$")  # 표 끝의 각주 표시 "(*)", "(주1)"
_COMPANY_WORD = re.compile(r"\(주\)|㈜|주식회사|\(유\)")
_SPACE = re.compile(r"\s+")
_REIT_SUFFIX = re.compile(r"위탁관리\s*부동산\s*투[자지]\s*회사$")  # 공시에 "투지회사"로 잘못 적힌 곳도 있다


def clean_name(name: str) -> str:
    """보이는 이름: 줄바꿈과 겹친 공백을 한 칸으로 줄이고 끝의 각주 표시를 뗀다."""
    text = _SPACE.sub(" ", name or "").strip()
    while True:
        stripped = _MARKER.sub("", text).strip()
        if stripped == text:
            return text
        text = stripped


def normalize_name(name: str) -> str:
    """같은 회사를 알아보는 이름: (주), ㈜, 주식회사와 모든 공백을 뺀다."""
    return _SPACE.sub("", _COMPANY_WORD.sub("", clean_name(name)))


def display_label(name: str) -> str:
    """그림에 쓸 짧은 이름: (주)를 빼고, 자리츠는 "신한알파광교(자리츠)"처럼 줄인다."""
    text = _SPACE.sub(" ", _COMPANY_WORD.sub("", clean_name(name))).strip()
    short = _REIT_SUFFIX.sub("", text).strip()
    return f"{short}(자리츠)" if short and short != text else text or name


def entity_key(name: str) -> str:
    return "name:" + normalize_name(name)


def reit_key(corp_code: str) -> str:
    return "reit:" + corp_code


_VEHICLE = ("투자신탁", "투자유한회사", "투자회사", "사모", "펀드", "투자조합", "신탁")


def kind_of(name: str) -> str:
    """이름만으로 가르는 점의 종류. 자리츠(부동산투자회사)는 subsidiary, 펀드류는 fund, 나머지는 company다."""
    plain = normalize_name(name)
    if "위탁관리부동산" in plain or "부동산투자회사" in plain or "리츠" in plain:
        return "subsidiary"
    if any(word in plain for word in _VEHICLE):
        return "fund"
    return "company"


def dart_url(rcept_no: str | None) -> str | None:
    return DART_VIEW.format(rcept_no) if rcept_no else None
