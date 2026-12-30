"""只读核对项目指定图，不列出其他图名，不导出任何登录信息。"""
from datetime import datetime
from kg_common import ROOT, TuGraphClient, write_json


def inspect():
    db = TuGraphClient(timeout=12, retries=1)
    summary = dict(
        at=datetime.now().astimezone().isoformat(timespec="seconds"),
        graph=db.graph,
        exists=db.graph_exists(),
    )
    if summary["exists"]:
        summary["nodes"] = {
            k: db.scalar(f"MATCH (n:{k}) RETURN count(n)")
            for k in ("Disease", "Symptom", "Examination", "Drug")
        }
        summary["edges"] = {
            k: db.scalar(f"MATCH ()-[r:{k}]->() RETURN count(r)")
            for k in ("HAS_SYMPTOM", "USES_DRUG", "RECOMMENDS_EXAM", "RELATED_DISEASE")
        }
        summary["missing_source"] = db.scalar(
            "MATCH ()-[r]->() WHERE r.qa_id IS NULL OR r.evidence IS NULL OR r.qa_id='' OR r.evidence='' RETURN count(r)"
        )
        summary["check"] = db.rows(
            'MATCH (d:Disease {name:"糖尿病"})-[:HAS_SYMPTOM]->(s:Symptom) RETURN DISTINCT s.name AS answer ORDER BY answer LIMIT 5'
        )
    write_json(ROOT / "results/v2/remote_check.json", summary)
    print(summary)


if __name__ == "__main__":
    try:
        inspect()
    except Exception as exc:
        print(
            type(exc).__name__,
            str(exc).split(":")[-1][:120] if "parse" in str(exc).lower() else "请核对网络、权限与图结构",
        )
        raise SystemExit(1)
