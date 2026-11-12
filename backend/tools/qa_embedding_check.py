"""BGE-M3 벡터가 쓸 만한지 확인한다: (1) 뜻이 맞는 쌍이 더 가까운지, (2) 변형(int8 등)이 기준(fp32 등)과 같은 벡터를 내는지, (3) 속도.

실행: cd backend && PYTHONUTF8=1 PYTHONPATH=. .venv/Scripts/python tools/qa_embedding_check.py [--compare fp32] [--speed]
모델 파일은 `python -m app.qa.embedding download [--variant fp32]`로 먼저 받는다.
"""
from __future__ import annotations

import argparse
import statistics
import time

from app.qa.embedding import DEFAULT_VARIANT, OnnxBgeM3, cosine

# (질문, 맞아야 하는 글, 틀려야 하는 글들)
PAIRS = [
    (
        "차입금 만기일",
        "차입금의 만기일은 2028년 10월 24일이며 만기일시상환 조건이다.",
        ["임대료는 월 3천만원이며 임대차계약 기간은 2년이다.", "이사회는 감독이사 2인과 법인이사 1인으로 구성된다."],
    ),
    (
        "배당금 총액과 1주당 배당금",
        "1. 배당금총액(원) | 21,673,268,640\n2. 1주당 배당금(원) | 보통주식 | 72",
        ["취득물건 | 에이원타워 당산 (서울특별시 영등포구 당산동4가 38-1)", "자금차입 기관은 SC제일은행과 KB국민은행이다."],
    ),
    (
        "부동산 취득 예정일은 언제인가",
        "부동산투자회사 부동산 취득. 취득가액(백만원) 163,000. 5. 취득예정일자 2026-08-13",
        ["회사는 연 4회 배당을 지급하는 분기결산 법인이다.", "담보부사채의 발행금리는 연 4.640%이다."],
    ),
    (
        "리츠가 유상증자로 얼마를 조달하나",
        "유상증자 결정. 신주의 종류와 수 보통주식 19,000,000주. 자금조달의 목적 채무상환자금 80,000,000,000원",
        ["임직원이 없는 서류상 회사로 우리사주조합이 결성되어 있지 않다.", "투자부동산의 공정가치 평가는 외부 감정평가법인이 수행했다."],
    ),
    (
        "How much was the loan interest rate",
        "The secured loan bears a floating interest rate of CD 91-day plus 1.45% per annum.",
        ["The tenant lease expires in December 2029 with a renewal option."],
    ),
]

# 변형끼리 같은 글의 벡터를 비교하는 글. 공시에서 흔한 모양(서술, 표 행, 숫자, 영문)을 섞었다.
SAMPLES = [
    "차입금의 만기일은 2028년 10월 24일이며 만기일시상환 조건이다.",
    "임대료는 월 3천만원이며 임대차계약 기간은 2년이다.",
    "1. 배당금총액(원) | 21,673,268,640\n2. 1주당 배당금(원) | 보통주식 | 72\n3. 시가배당률(%) | 보통주식 | 1.35",
    "취득물건 | 에이원타워 당산 (서울특별시 영등포구 당산동4가 38-1)\n취득가액(백만원) | 163,000\n자산총액대비(%) | 18.8",
    "회사는 부동산투자회사법 제14조의3에 따라 법인이사, 감독이사 제도를 도입하여 법인이사 1인, 감독이사 2인을 선임하고 있다.",
    "담보부사채 발행금액 1,250억원. 제10-1회: 500억원, 제10-2회: 750억원. 발행금리: 제10-1회 4.640%, 제10-2회 4.844%.",
    "롯데호텔 L7 홍대 취득가액은 1,300억원이며 감정평가액은 1,421억원이다.",
    "신주 발행가액 확정발행가 4,755원. 자금조달의 목적: 채무상환자금 800억원, 운영자금 103억원.",
    "The secured loan bears a floating interest rate of CD 91-day plus 1.45% per annum, maturing in October 2028.",
    "Illini Tower is a multi-tenant office building located in Chicago, Illinois, acquired in 2019.",
    "투자부동산은 최초 인식 시 취득원가로 측정하며, 후속적으로는 공정가치모형을 적용한다.",
    "장기 차입금 | 단기사채 | 사채\n차입금(사채 포함) | 947,000,000 | 107,000,000 | 525,000,000 | 1,579,000,000",
    "회사는 회생절차개시 신청 후 ARS 프로그램의 적용을 신청하였으며 법원은 개시여부 결정을 보류하였다.",
    "주주배정후 실권주 일반공모 방식으로 보통주 19,000,000주를 신규 발행한다.",
    "대출약정에 따라 담보인정비율(LTV)은 60%를 초과할 수 없으며 이자보상배율은 1.5배 이상을 유지해야 한다.",
    "영업수익은 임대수익 82,110백만원이며 전기 대비 3.2% 증가하였다.",
    "이사회결의일 2026-09-29. 사외이사 참석 여부: 해당 없음. 감독이사 2인 참석.",
    "자산관리회사는 신한리츠운용이며 자산관리 수수료는 매 분기 말 자산총액의 0.2%를 지급한다.",
    "주요 임차인은 롯데쇼핑 주식회사이며 임대차 기간은 2037년까지로 책임임차 구조이다.",
    "리파이낸싱 목적으로 단기사채 1,250억원을 담보부사채 2년 만기로 차환한다.",
    "연결대상 종속회사가 없어 별도로 연결재무제표를 작성하지 아니한다.",
    "배당기준일 2026-09-30, 배당금 지급 예정일은 정기주주총회일로부터 1개월 이내이다.",
    "건물 연면적 24,531㎡, 대지면적 1,852㎡, 용도 업무시설, 지상 20층 지하 6층.",
]


def semantic(embedder: OnnxBgeM3) -> bool:
    ok = True
    for query, good, bad in PAIRS:
        vectors = embedder.embed([query, good, *bad])
        q, g, rest = vectors[0], vectors[1], vectors[2:]
        sims = [cosine(q, r) for r in rest]
        passed = cosine(q, g) > max(sims)
        ok &= passed
        print(f"{'ok  ' if passed else 'FAIL'} {query!r}: 맞는 글 {cosine(q, g):.3f}, 틀린 글 " + ", ".join(f"{s:.3f}" for s in sims))
    return ok


def compare(base: OnnxBgeM3, other: OnnxBgeM3) -> None:
    a, b = base.embed(SAMPLES), other.embed(SAMPLES)
    sims = [cosine(x, y) for x, y in zip(a, b)]
    print(f"{base.model_name} 대 {other.model_name}: 같은 글 {len(sims)}개의 코사인 평균 {statistics.mean(sims):.4f}, 최소 {min(sims):.4f}")
    # 순위가 같은지: 질문마다 맞는 글이 1등인지도 변형별로 본다
    for embedder in (base, other):
        print(f"  {embedder.model_name}:")
        semantic(embedder)


def speed(embedder: OnnxBgeM3, repeat: int = 3) -> None:
    texts = [t * 6 for t in SAMPLES][:16] * repeat  # 600~900자 안팎의 글
    embedder.embed(texts[:2])  # 모델 열기와 예열
    start = time.perf_counter()
    embedder.embed(texts)
    seconds = time.perf_counter() - start
    chars = sum(len(t) for t in texts)
    print(f"{embedder.model_name}: {len(texts)}개({chars // len(texts)}자 안팎) {seconds:.1f}초 = 초당 {len(texts) / seconds:.1f}개")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default=DEFAULT_VARIANT)
    parser.add_argument("--compare", help="기준으로 삼을 변형(예: fp32)")
    parser.add_argument("--speed", action="store_true")
    args = parser.parse_args()
    embedder = OnnxBgeM3(variant=args.variant)
    print(f"[의미 확인] {embedder.model_name}")
    ok = semantic(embedder)
    if args.compare:
        compare(OnnxBgeM3(variant=args.compare), embedder)
    if args.speed:
        speed(embedder)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
