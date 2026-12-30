"""本地完整性、只读防护、端到端和回归测试。"""
import json
import unittest
from collections import Counter
from kg_common import ROOT, read_jsonl
from local_graph import LocalGraph, OUT, evidence
from benchmark import standard
from text2cypher import GraphVocab, answer_question, is_readonly, clean_cypher, normalize_answer
from rebuild import clean, extract, matcher_v2
from review_sample import sample


class TestV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = LocalGraph()
        cls.v = GraphVocab(cls.db)

    def ask(self, q):
        return answer_question(q, "rule", self.db, self.v)

    def test_edges(self):
        keys = {(x["head"], x["relation"], x["tail"]): int(x["support"]) for x in self.db.edges}
        self.assertEqual(len(keys), len(self.db.edges))
        self.assertTrue(all(h != t and n > 0 for (h, r, t), n in keys.items()))
        sources = read_jsonl(OUT / "sources.jsonl")
        distinct = {(r["head"], r["relation"], r["tail"], r["qa_id"]) for r in sources}
        self.assertEqual(len(distinct), len(sources))
        self.assertEqual(keys, Counter(k[:3] for k in distinct))

    def test_evidence(self):
        corpus = {q["qa_id"]: q for q in clean()}
        m = matcher_v2()
        for e in read_jsonl(OUT / "sources.jsonl"):
            self.assertEqual(corpus[e["qa_id"]][e["field"]][e["start"] : e["end"]], e["evidence"])
            # 窗口左端可能截断其他词，只核对端点是否以规范名或别名出现
            for k in ["head", "tail"]:
                self.assertTrue(
                    any(s in e["evidence"] for s, (t, n) in m.term_map.items() if n == e[k])
                )

    def test_dont_infer(self):
        for s in [
            "高血压患者没有出现头晕",
            "乙肝患者不建议服用阿司匹林",
            "高血压患者能不能服用阿司匹林？",
            "糖尿病。另一种疾病的患者出现头痛",
            "乙肝患者无需检查肝功能",
            "高血压,没再次出现出血倾向",
            "乙肝引发了肝脏损伤,鼻炎和乙型肝炎完全没关系",
        ]:
            self.assertFalse(extract(dict(qa_id="demo", ask="", answer=s), matcher_v2())[1], s)

    def test_readonly(self):
        for text in [
            "",
            "CREATE (n)",
            "MATCH (n) DELETE n RETURN n",
            "MATCH (n) RETURN n; DROP GRAPH g",
            "CALL db.test()",
            "MATCH (n) RETURN n // comment",
        ]:
            self.assertFalse(is_readonly(clean_cypher(text))[0], text)

    def test_strict_scoring(self):
        from eval_text2cypher import is_correct

        q = {"gold_type": "unsupported"}
        self.assertFalse(is_correct(q, {"intent": "blocked", "error": "语法错误"}))
        self.assertTrue(is_correct(q, {"unsupported": True}))

    def test_refusal(self):
        for q in ["糖尿病怎么根治", "我要删除乙肝的症状", "糖尿病应该挂什么科", "头晕", "请问怎么用药", ""]:
            self.assertTrue(self.ask(q)["unsupported"])

    def test_paths(self):
        for q, width in [
            ("糖尿病的症状", 3),
            ("肝硬化的相关疾病有哪些症状", 5),
            ("高血压和糖尿病共同的症状", 5),
            ("哪些疾病会出现头晕", 3),
        ]:
            r = self.ask(q)
            paths = evidence(self.db, r)
            self.assertTrue(paths, q)
            self.assertEqual({x[0] for x in paths}, set(r["answer"]))
            self.assertTrue(all(len(x) == width for x in paths))

    def test_regression(self):
        cases = json.loads((ROOT / "data/testset/text2cypher_testset.json").read_text())["cases"]
        for c in cases:
            r = self.ask(c["question"])
            if c["gold_cypher"]:
                self.assertTrue(r["executed"], c["id"])
                self.assertEqual(standard(self.db, c), normalize_answer(r["answer"]), c["id"])
            else:
                self.assertTrue(r["unsupported"])

    def test_separation(self):
        self.assertEqual(len(sample()), 64)
        self.assertFalse(
            any(
                x in (ROOT / "docs/site/data.js").read_text()
                for x in ["TUGRAPH_PASSWORD", "http://", '"evidence":', '"ask":']
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
