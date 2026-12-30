"""本地重建。仅从源 CSV 和词典产生 V2 图，历史预测和标注只用于评估。"""
import csv
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256

from kg_common import ROOT, norm_text, load_lexicon, read_jsonl, write_json, write_jsonl
from extract_rule import LexiconMatcher
from build_kg import REL_DOMAIN
from eval_extraction import evaluate
from preprocess import RAW

OUT = ROOT / "results/v2"
PROC = ROOT / "data/processed"
ANNOT = ROOT / "data/annotations"
TYPES = {
    "Symptom": "HAS_SYMPTOM",
    "Drug": "USES_DRUG",
    "Examination": "RECOMMENDS_EXAM",
    "Disease": "RELATED_DISEASE",
}
NEG = re.compile(
    "不能|不应|不宜|不必|不可|不需要|禁止|禁用|慎用|拒绝|不建议|不用|排除|避免|没有|否认|并无|未见|并非|不是|不会|不伴|无需|未发现|无明显|无症状|勿服|无$|未$|没$"
)
CUES = {
    "Symptom": "出现|伴有|伴随|常有|表现|症状|会有|引起|导致|可有|致使|可见|多见|主诉|并发",
    "Drug": "服用|口服|用药|药物|药品|使用|治疗|可用|建议用|首选|注射|应用|加用|给予|吃药|服食|运用",
    "Examination": "检查|检测|测定|监测|化验|复查|筛查|建议查|需要查|做个|测量|需查|查一下",
    "Disease": "并发|导致|引起|发展为|演变为|继发|合并|诱发|伴发|引发|致使",
}


def clean():
    seen = set()
    stats = Counter()
    with RAW.open(encoding="gb18030", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f), 1):
            stats["raw"] += 1
            a, b = (
                re.sub(r"[\s\u200b\ufeff\x00]+", "", norm_text(row[k])) for k in ("ask", "answer")
            )
            if len(a) < 4 or len(b) < 20:
                stats["short"] += 1
                continue
            key = tuple(re.sub(r"[，,。.!?、;:]+", "", v).casefold() for v in (a, b))
            if key in seen:
                stats["duplicate"] += 1
                continue
            seen.add(key)
            yield dict(qa_id=f"neike_{idx:05}", ask=a, answer=b)
    stats["kept"] = len(seen)
    write_json(OUT / "clean.json", dict(stats, sha256=sha256(RAW.read_bytes()).hexdigest()))


def matcher_v2():
    lex = load_lexicon()["types"]
    # 泛称不得自动升级成更具体的疾病或检查
    for label, name, aliases in [
        ("Disease", "溃疡性结肠炎", ["结肠炎", "慢性结肠炎"]),
        ("Disease", "慢性胃炎", ["胃炎"]),
        ("Examination", "腹部B超", ["B超", "彩超"]),
        ("Symptom", "咽痛", ["咽干"]),
        ("Symptom", "呕吐", ["干呕"]),
    ]:
        for alias in aliases:
            lex[label][name].remove(alias)
    for name, values in {
        "多尿": ["尿频", "夜尿多", "夜尿增多"],
        "多食": ["容易饿", "饥饿感"],
        "鼻出血": ["牙龈出血", "出血倾向"],
        "呕血": ["咯血"],
        "耳鸣": ["听力下降"],
        "肝掌": ["蜘蛛痣"],
        "黄疸": ["尿黄"],
        "口干": ["口苦"],
        "关节痛": ["腰背痛", "腰痛", "腰疼"],
        "鼻塞": ["流鼻涕", "流涕", "打喷嚏"],
    }.items():
        for v in values:
            lex["Symptom"][name].remove(v)
            lex["Symptom"][v] = []
    for label, additions in {
        "Symptom": {"气促": ["呼吸急促"], "心慌": [], "咽干": [], "干呕": [], "胸部不适": []},
        "Examination": {
            "B超": [],
            "彩超": [],
            "血压测量": ["测量血压", "监测血压", "量血压", "血压测定"],
            "心电图": ["心电图检查"],
            "头颅MRI": ["头颅MR", "脑部核磁共振"],
        },
        "Disease": {
            "慢性胃炎": ["慢性浅表性胃炎"],
            "胃炎": [],
            "结肠炎": ["慢性结肠炎"],
            "甲亢": ["甲状腺机能亢进"],
            "肝硬化": ["肝硬变"],
        },
    }.items():
        existing = {s for name, aliases in lex[label].items() for s in [name, *aliases]}
        for name, aliases in additions.items():
            if name not in existing or name in lex[label]:
                lex[label].setdefault(name, []).extend(a for a in aliases if a not in existing)
    write_json(OUT / "lexicon.json", {"types": lex})
    return LexiconMatcher({"types": lex})


def links(s, matcher):
    """单病叙述允许连续列举，多病叙述只采用近邻。避免整段疾病与实体做笛卡尔积。"""
    if re.search(r"怎么办|能否|是不是|是否|可以吗|会不会|能不能", s):
        return
    ms = matcher.find(s)
    diseases = [m for m in ms if m["type"] == "Disease"]
    for obj in ms:
        typ = obj["type"]
        heads = [d for d in diseases if d["end"] <= obj["start"]]
        if not heads:
            # 症状在前，末尾明确诊断的单病叙述
            if typ == "Symptom" and len(diseases) == 1:
                d = diseases[0]
                gap = s[obj["end"] : d["start"]]
                if (
                    len(gap) < 95
                    and re.search("确诊|诊断为|检查说是得了|查出患有", gap)
                    and not NEG.search(s[max(0, obj["start"] - 7) : obj["start"]])
                ):
                    yield d, obj, typ, len(gap)
            continue
        d = heads[-1]
        if d["name"] == obj["name"]:
            continue
        between = s[d["end"] : obj["start"]]
        if between.startswith(("药物", "药", "抗体")):
            continue
        single = len({x["name"] for x in diseases}) == 1
        if len(between) > 140 or (not single and (len(between) > 40 or between.count(",") > 1)):
            continue
        if re.search(r"没(?:有)?(?:再次)?出现", between.split(",")[-1]):
            continue
        if typ == "Disease" and re.search(r"没关系|无关|并不相关|没有关系", s[obj["end"] : obj["end"] + 18]):
            continue
        if (
            NEG.search(between.split(",")[-1])
            or re.search(r"(?:不建议|不能|避免|禁用|没有|否认)[^,]{0,12}(?:,[^,]{1,7}){1,3},?$", between)
            or NEG.search(s[max(0, d["start"] - 5) : d["start"]])
        ):
            continue
        if re.search(r"无[\u4e00-\u9fff]{0,3}$|不$|不吃|不主张|停用|停服|排除了", between):
            continue
        if typ == "Disease":
            if "、" in between or len(between) > 17 or not re.search(CUES[typ], between):
                continue
            if re.search("是由|由于|继发于", between):
                continue
        else:
            after = s[obj["end"] :].split(",")[0][:7]
            if not re.search(CUES[typ], between[-36:] + after):
                continue
            if typ == "Drug" and re.search("过敏|副作用|禁忌|耐药", after):
                continue
            if typ == "Examination" and re.match("异常|受损|损害|不全|升高|降低", after):
                continue
        yield d, obj, typ, len(between)


def extract(qa, m):
    counts = Counter((x["type"], x["name"]) for x in m.find(qa["ask"] + "。" + qa["answer"]))
    best = {}
    for field in ("answer", "ask"):
        for part in re.findall(r"[^。.!?;]+[。.!?;]?", qa[field]):
            if part.endswith("?") or (field == "ask" and re.search("吗|呢|如何|什么|哪|求助|请问", part)):
                continue
            s = part.rstrip("。.!?;")
            for d, x, t, dist in links(s, m):
                if field == "ask" and t != "Symptom":
                    continue
                # 保留端点完整的原文窗口，限制对话信息暴露
                left = max(0, min(d["start"], x["start"]) - 10)
                right = min(len(s), max(d["end"], x["end"]) + 14)
                evidence = s[left:right]
                key = (d["name"], TYPES[t], x["name"])
                rank = (field != "answer", dist, len(evidence))
                if key not in best or rank < best[key][0]:
                    best[key] = (
                        rank,
                        dict(
                            qa_id=qa["qa_id"],
                            field=field,
                            evidence=evidence,
                            start=qa[field].find(s) + left,
                            end=qa[field].find(s) + right,
                            scope="case_specific",
                            head=key[0],
                            relation=key[1],
                            tail=key[2],
                        ),
                    )
    return counts, best


def export(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    new = matcher_v2()
    originals = read_jsonl(PROC / "dialogues.jsonl")
    oldpred = {r["qa_id"]: r for r in read_jsonl(PROC / "rule_all.jsonl")}
    raw = {r["qa_id"]: r for r in clean()}
    counts = Counter()
    supports = defaultdict(list)
    preds = {}
    for qid, qa in raw.items():
        ents, rels = extract(qa, new)
        counts.update(ents)
        preds[qid] = {"entities": set(ents), "relations": set(rels)}
        for key, item in rels.items():
            supports[key].append(item)
    gold = read_jsonl(ANNOT / "gold_15.jsonl")
    assert all(g["qa_id"] in preds for g in gold)
    write_json(OUT / "gold_eval.json", evaluate(gold, preds, "v2"))
    # 按旧版词典投影后再对照旧标注，避免把词表拆分与关系判断混为一谈
    legacy = LexiconMatcher()

    def project(t, n):
        return legacy.term_map.get(n, (t, n))[1]

    aligned = {
        qid: {
            "entities": {(t, project(t, n)) for t, n in p["entities"]},
            "relations": {
                (project("Disease", h), r, project(REL_DOMAIN[r][1], t))
                for h, r, t in p["relations"]
            },
        }
        for qid, p in preds.items()
    }
    write_json(OUT / "gold_aligned.json", evaluate(gold, aligned, "v2_legacy_terms"))
    nodes = [dict(type=t, name=n, mention_count=v) for (t, n), v in sorted(counts.items())]
    edges = []
    sources = []
    for (h, r, t), support in sorted(supports.items()):
        ht, tt = REL_DOMAIN[r]
        assert (ht, h) in counts and (tt, t) in counts
        ranked = sorted(support, key=lambda p: (p[0], p[1]["qa_id"]))
        for _, ev in ranked:
            assert raw[ev["qa_id"]][ev["field"]][ev["start"] : ev["end"]] == ev["evidence"]
            sources.append(ev)
        first = ranked[0][1]
        edges.append(
            dict(
                head=h,
                head_type=ht,
                relation=r,
                tail=t,
                tail_type=tt,
                qa_id=first["qa_id"],
                evidence=first["evidence"],
                scope=first["scope"],
                method="rule",
                support=len(support),
            )
        )
    export("nodes.csv", nodes)
    export("edges.csv", edges)
    write_jsonl(OUT / "sources.jsonl", sources)
    audited = json.loads((ANNOT / "relation_sample_30.json").read_text())["items"]
    # 跟踪旧三元组的保留情况，不把旧证据的标签移植到新证据上
    retention = Counter(
        (
            str(a["label"])
            + ("_kept" if (a["head"], a["relation"], a["tail"]) in supports else "_lost")
        )
        for a in audited
    )
    stats = dict(
        nodes=len(nodes),
        edges=len(edges),
        sources=len(sources),
        unique_sources=len({x["qa_id"] for x in sources}),
        types=Counter(n["type"] for n in nodes),
        relations=Counter(e["relation"] for e in edges),
        diseases_with_out_edges=len({e["head"] for e in edges}),
        old_review_retention=retention,
        repeated=sum(e["support"] > 1 for e in edges),
        baseline_documents=sum(bool(r["relations"]) for r in oldpred.values()),
        original_dialogues=len(originals),
        isolated=len(
            set(counts) - {(e[k + "_type"], e[k]) for e in edges for k in ("head", "tail")}
        ),
    )
    write_json(OUT / "graph.json", stats)
    print(stats)


if __name__ == "__main__":
    run()
