"""지분 그래프. 공시에서 읽은 지분 관계를 Postgres에 쌓고(collect, curated), Neo4j에 옮겨(load) API가 실질 지분을 읽게 한다.

흐름: OpenDART(최대주주, 타법인 출자 현황) 또는 사람이 공시 원문에서 확인해 적은 구조(data/*.json) -> ownership_entity,
ownership_edge -> `python -m app.ownership load` -> Neo4j (:Entity)-[:OWNS {share}]->(:Entity) -> GET /graph/{reit_id}.
"""
