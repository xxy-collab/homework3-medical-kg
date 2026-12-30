"""内存图引擎。按版本加载 CSV，所有语句在本机执行。"""
import csv
import json
import re

import kuzu
from kg_common import ROOT, TuGraphError
from init_schema import EDGE_SCHEMA, VERTEX_LABELS
from text2cypher import is_readonly

OUT = ROOT / "results/v2"


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class LocalGraph:
    def __init__(self, baseline=False):
        self.graph = "V1" if baseline else "V2"
        self.url = "Kùzu · 内存图"
        self.lexicon = json.loads(
            (
                ROOT / "data/dictionary/lexicon.json" if baseline else OUT / "lexicon.json"
            ).read_text()
        )
        self.nodes, self.edges = [
            records(ROOT / f"data/processed/kg_{k}.csv" if baseline else OUT / f"{k}.csv")
            for k in ("nodes", "edges")
        ]
        self.db = kuzu.Database(":memory:", buffer_pool_size=128 * 1024 * 1024, max_num_threads=2)
        self.conn = kuzu.Connection(self.db)
        self.conn.set_query_timeout(4000)
        run = self.conn.execute
        for k in VERTEX_LABELS:
            run(f"CREATE NODE TABLE {k}(name STRING,mention_count INT64,PRIMARY KEY(name))")
        for k, (a, b) in EDGE_SCHEMA.items():
            run(
                f"CREATE REL TABLE {k}(FROM {a} TO {b},qa_id STRING,evidence STRING,scope STRING,method STRING,support INT64)"
            )
        run("BEGIN TRANSACTION")
        for n in self.nodes:
            assert n["type"] in VERTEX_LABELS
            run(
                "CREATE (n:" + n["type"] + " {name:$v,mention_count:$n})",
                {"v": n["name"], "n": int(n["mention_count"])},
            )
        for e in self.edges:
            k = e["relation"]
            a, b = EDGE_SCHEMA[k]
            assert [e["head_type"], e["tail_type"]] == [a, b]
            run(
                f"MATCH (a:{a} {{name:$h}}),(b:{b} {{name:$t}}) CREATE (a)-[:{k} "
                + "{qa_id:$id,evidence:$ev,scope:$sc,method:$m,support:$n}]->(b)",
                dict(
                    h=e["head"],
                    t=e["tail"],
                    id=e["qa_id"],
                    ev=e["evidence"],
                    sc=e["scope"],
                    m=e["method"],
                    n=int(e["support"]),
                ),
            )
        run("COMMIT")
        self.counts = {k: self.rows(f"MATCH (n:{k}) RETURN count(n)")[0][0] for k in VERTEX_LABELS}
        self.rel_counts = {
            k: self.rows(f"MATCH ()-[r:{k}]->() RETURN count(r)")[0][0] for k in EDGE_SCHEMA
        }
        assert sum(self.counts.values()) == len(self.nodes) and sum(
            self.rel_counts.values()
        ) == len(self.edges)

    def rows(self, query, graph=None):
        valid, reason = is_readonly(query)
        if not valid:
            raise TuGraphError(reason)
        if re.search(
            r"\b(READ_\w+|INSTALL|ATTACH|COPY|EXPORT|IMPORT|LOAD|CALL|UNWIND)\b", query, re.I
        ):
            raise TuGraphError("只执行图内只读查询")
        try:
            return self.conn.execute(query).get_all()
        except RuntimeError as exc:
            raise TuGraphError(str(exc).splitlines()[0][:180]) from exc

    def schema(self):
        return dict(
            vertices={k: ["name", "mention_count"] for k in self.counts},
            edges={k: {"constraints": [v]} for k, v in EDGE_SCHEMA.items()},
        )


def evidence(db, outcome):
    """按原路径逐条返回两个端点之间的证据，两跳路径保留两段。"""
    if not outcome.get("executed") or not outcome.get("answer"):
        return []
    parts = re.split(r"\bRETURN\b", outcome["cypher"], maxsplit=1, flags=re.I)
    if len(parts) < 2 or re.search(r"\bWITH\b", parts[0], re.I):
        return []
    projection = re.search(r"(?:DISTINCT\s+)?(\w+)\.name|count\(\s*(\w+)\s*\)", parts[1], re.I)
    names = []

    def label(m):
        var = m[1] or "proof" + str(len(names))
        names.append(var)
        return "[" + var + ":"

    match = re.sub(r"\[\s*(\w*)\s*:", label, parts[0])
    if not names or not projection:
        return []
    col = projection[1] or projection[2]
    fields = ",".join(f"{v}.qa_id,{v}.evidence" for v in names)
    q = f"{match} RETURN {col}.name AS item,{fields} ORDER BY item LIMIT 100"
    try:
        proofs = db.rows(q)
    except TuGraphError:
        return []
    return [
        row for row in proofs if isinstance(outcome["answer"], int) or row[0] in outcome["answer"]
    ]
