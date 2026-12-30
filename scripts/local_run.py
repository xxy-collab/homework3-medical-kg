"""复核脚本，可离线重复执行。原始数据和既有预测只读。"""
import sys
import subprocess
from kg_common import ROOT
from local_graph import OUT


def run(script, *args):
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *args],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(r.stdout)
    r.check_returncode()
    return r.stdout


if __name__ == "__main__":
    run("rebuild.py")
    run("review_sample.py")
    run("benchmark.py")
    run("path_check.py")
    run("rescore.py")
    if (OUT / "fresh_llm_schema_fewshot.jsonl").exists():
        run("bind_entities.py")
    run("export_site.py")
    (OUT / "cli.txt").write_text(
        "".join(run("qa_cli.py", "--local", "-q", q) for q in ["糖尿病的症状有哪些？", "高血压应该挂哪个科室？"])
    )
    (OUT / "run.txt").write_text(run("check_all.py"))
    (OUT / "tests.txt").write_text(run("test_v2.py"))
    run("standalone.py")
