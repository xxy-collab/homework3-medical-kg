"""把终端文本渲染成深色终端风格 PNG（用于报告截图）。

依赖本机 Google Chrome 无头模式；可用环境变量 CHROME_BIN 指定浏览器路径。
用法：
  python scripts/make_terminal_shot.py --title "python scripts/test_connection.py" \
      --text-file /tmp/output.txt --out docs/screenshots/04-terminal-connection.png
"""
from __future__ import annotations

import argparse
import html
import os
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

CHROME_CANDIDATES = [
    os.environ.get("CHROME_BIN", ""),
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
]


def display_width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in s)


def wrap_lines(lines: list[str], width: int = 168) -> list[str]:
    out = []
    for line in lines:
        line = line.rstrip("\n")
        if display_width(line) <= width:
            out.append(line)
            continue
        buf, w = "", 0
        for ch in line:
            cw = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
            if w + cw > width:
                out.append(buf); buf, w = "", 0
            buf += ch; w += cw
        if buf:
            out.append(buf)
    return out


def render(title: str, text: str, out_path: str | os.PathLike, width: int = 1400) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = wrap_lines(text.rstrip().splitlines())
    height = min(4200, max(360, 92 + len(lines) * 25))
    body = "\n".join(html.escape(x) for x in lines)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;padding:0;background:#0b0f14;}}
.win{{width:{width - 40}px;margin:20px;border-radius:12px;overflow:hidden;
      box-shadow:0 12px 40px rgba(0,0,0,.55);border:1px solid #263041;background:#0d1117;}}
.bar{{height:38px;background:#161b22;display:flex;align-items:center;padding:0 14px;border-bottom:1px solid #263041;}}
.dot{{width:12px;height:12px;border-radius:50%;margin-right:8px;display:inline-block;}}
.title{{color:#8b949e;font:13px -apple-system,"PingFang SC",Menlo,monospace;margin-left:10px;}}
pre{{margin:0;padding:20px 24px;color:#d6deeb;font:13.5px/1.72 Menlo,"SF Mono","PingFang SC",Monaco,monospace;
    white-space:pre-wrap;word-break:break-all;}}
</style></head><body><div class="win"><div class="bar">
<span class="dot" style="background:#ff5f56"></span><span class="dot" style="background:#ffbd2e"></span>
<span class="dot" style="background:#27c93f"></span><span class="title">{html.escape(title)}</span>
</div><pre>{body}</pre></div></body></html>"""
    tmp_html = Path(tempfile.gettempdir()) / "medkg_term_shot.html"
    tmp_html.write_text(page, encoding="utf-8")
    chrome = next((c for c in CHROME_CANDIDATES if c and Path(c).exists()), "")
    if not chrome:
        raise RuntimeError("未找到 Chrome/Chromium，可用 CHROME_BIN 指定")
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-sandbox",
                    f"--window-size={width},{height}", f"--screenshot={out_path}", tmp_html.as_uri()],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--title", required=True)
    parser.add_argument("--text-file", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--width", type=int, default=1400)
    args = parser.parse_args()
    text = Path(args.text_file).read_text(encoding="utf-8")
    p = render(args.title, text, args.out, args.width)
    print(f"saved {p}")


if __name__ == "__main__":
    main()
