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
from text2cypher import (METHODS, METHOD_LABELS, GraphVocab, answer_question,
                         read_graph_schema)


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
    parser.add_argument("-q", "--question", default="")
    args = parser.parse_args()

    db = TuGraphClient()
    vocab = GraphVocab(db)
    schema = read_graph_schema(db)
    api = LLMClient() if args.method != "rule" else None
    print("=" * 66)
    print(" 医学知识图谱问答系统（TuGraph + Text2Cypher）")
    print(f" 图库：{db.url} / {db.graph}   |   方法：{METHOD_LABELS[args.method]}")
    print("=" * 66)

    if args.question:
        show(answer_question(args.question, args.method, db, vocab=vocab, schema=schema, api=api))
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
            show(answer_question(question, args.method, db, vocab=vocab, schema=schema, api=api))
        except Exception as exc:  # noqa: BLE001
            print(f"处理失败：{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
