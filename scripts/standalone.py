"""将站点打包成可双击的离线 HTML，不读取项目中的其他文件。"""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
site = root / "docs/site"
html = (site / "index.html").read_text(encoding="utf-8")
css = (site / "style.css").read_text(encoding="utf-8")
html = html.replace('<link rel="stylesheet" href="style.css">', f"<style>{css}</style>")
scripts = []
for filename in ["data.js", "app.js"]:
    html = html.replace(f'<script defer src="{filename}"></script>', "")
    source = (site / filename).read_text(encoding="utf-8")
    assert "</script" not in source.lower()
    scripts.append("<script>" + source + "</script>")
html = html.replace("</body>", "".join(scripts) + "</body>")
dest = root / "output/医疗知识图谱-离线演示.html"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(html, encoding="utf-8")
print(dest.name, dest.stat().st_size)
