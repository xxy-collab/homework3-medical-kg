"""交互式医疗知识图谱问答（CLI）。

用法：
  python scripts/qa_cli.py                                   # 默认规则方法交互
  python scripts/qa_cli.py --method llm_schema_fewshot       # 大模型方法交互
  python scripts/qa_cli.py --method rule -q "高血压有哪些常见症状？"
  printf "高血压有哪些症状？\\nexit\\n" | python scripts/qa_cli.py

展示内容：问题 -> 方法 -> 生成的 Cypher -> 图数据库原始结果 -> 自然语言回答。
"""
from __future__ import annotations

import argparse

from kg_common import LLMClient, TuGraphClient
from text2cypher import METHODS, METHOD_LABELS, GraphVocab, answer_question, read_graph_schema


def show(outcome: dict) -> None:
    print("-" * 66)
    print(f"问题：{outcome['question']}")
    print(f"方法：{METHOD_LABELS.get(outcome['method'], outcome['method'])}")
    if outcome.get("unsupported"):
        print(f"判定：无法回答（{outcome.get('reason')}）")
    elif outcome.get("error"):
        print(f"错误：{outcome['error']}")
    else:
        print(f"生成的 Cypher：\n  {outcome.get('cypher')}")
        rows = outcome.get("rows") or []
        print(f"图查询结果（{len(rows)} 条）：")
        for i, row in enumerate(rows[:10], 1):
            print(f"  {i}. {row}")
        if len(rows) > 10:
            print(f"  ...（其余 {len(rows) - 10} 条省略）")
    print(f"自然语言回答：{outcome.get('natural_language')}")
    print(f"耗时：{outcome.get('seconds')}s")
    print("-" * 66)


def main() -> None:
    parser = argparse.ArgumentParser(description="医疗知识图谱问答系统")
    parser.add_argument("--method", default="rule", choices=METHODS)
    parser.add_argument("--bind-names", action="store_true", help="按实体类别归一化模型查询中的别名")
    parser.add_argument("--gguf", help="本地 Qwen GGUF 路径，配合 --local 和大模型方法使用")
    parser.add_argument("--local", action="store_true", help="从 V2 CSV 加载内存图，无需远端凭据")
    parser.add_argument("-q", "--question", default="")
    args = parser.parse_args()

    if args.local:
        from local_graph import LocalGraph

        db = LocalGraph()
    else:
        db = TuGraphClient()
    vocab = GraphVocab(db)
    schema = db.schema() if args.local else read_graph_schema(db)
    if args.gguf:
        if not args.local or args.method == "rule":
            parser.error("--gguf 需同时指定 --local 和大模型方法")
        from llm_check import Offline

        api = Offline(args.gguf)
    else:
        api = LLMClient() if args.method != "rule" else None
    print("=" * 66)
    print(" 医学知识图谱问答系统（" + ("Kùzu" if args.local else "TuGraph") + " + Text2Cypher）")
    print(f" 图库：{db.graph}   |   方法：{METHOD_LABELS[args.method]}")
    print("=" * 66)

    def ask(q):
        from local_graph import evidence

        result = answer_question(
            q, args.method, db, vocab=vocab, schema=schema, api=api, bind_names=args.bind_names
        )
        show(result)
        for row in evidence(db, result)[:5]:
            print("证据", row[0], " | ".join(str(x) for x in row[1:]))
        print("审核状态：语料自动抽取，未经医学核验。")

    if args.question:
        ask(args.question)
        return
    while True:
        try:
            question = input("问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n问答结束。")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q", "退出"}:
            print("问答结束。")
            break
        try:
            ask(question)
        except Exception as exc:  # noqa: BLE001
            print(f"处理失败：{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
