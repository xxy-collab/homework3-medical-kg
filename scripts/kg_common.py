"""公共工具：.env 解析、TuGraph REST 客户端、OpenAI 兼容大模型客户端、JSON 工具。

设计要点：
- 所有凭据只从环境变量 / 本地 .env 读取，绝不写入源码、结果或日志；
- TuGraph 走 HTTP REST(/login + /cypher)，只发送只读或导入所需的语句；
- 大模型客户端同时兼容本地 llama-server 与阿里云 DashScope(Qwen Plus) 等 OpenAI 兼容接口。
"""
from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterable

import requests

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
def load_env(path: str | os.PathLike | None = None) -> None:
    """读取 .env（KEY=VALUE），不覆盖已经存在的环境变量。"""
    env_file = Path(path or os.environ.get("ENV_FILE", ROOT / ".env"))
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, "").strip() or default)
    except ValueError:
        return default


# --------------------------------------------------------------------------- #
# TuGraph REST 客户端
# --------------------------------------------------------------------------- #
class TuGraphError(RuntimeError):
    pass


class TuGraphClient:
    """通过 TuGraph HTTP REST 接口执行 Cypher。

    文档：TuGraph 7.client-tools/9.restful-api-legacy
      POST /login  {"user": "...", "password": "..."} -> {"jwt": "..."}
      POST /cypher {"script": "...", "graph": "..."}  Authorization: Bearer <jwt>
    """

    def __init__(self, url: str | None = None, graph: str | None = None,
                 user: str | None = None, password: str | None = None,
                 timeout: int = 30, retries: int = 3):
        load_env()
        self.url = (url or env("TUGRAPH_URL", "http://127.0.0.1:7070")).rstrip("/")
        self.graph = graph or env("TUGRAPH_GRAPH", "medical_kg_cn")
        self.user = user or env("TUGRAPH_USER", "admin")
        self.password = password if password is not None else env("TUGRAPH_PASSWORD")
        if not self.password:
            raise TuGraphError("未提供 TuGraph 密码：请在 .env 设置 TUGRAPH_PASSWORD 或通过环境变量传入")
        self.timeout = timeout
        self.retries = retries
        self.session = requests.Session()
        # 直连远端/本地实例，不走系统代理（代理会让内网/直连地址失败）
        self.session.trust_env = False
        self.jwt: str | None = None
        self.login()

    # -- HTTP ------------------------------------------------------------- #
    def login(self) -> None:
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = self.session.post(
                    self.url + "/login",
                    json={"user": self.user, "password": self.password},
                    timeout=self.timeout,
                )
                if resp.status_code != 200:
                    raise TuGraphError(f"登录失败 HTTP {resp.status_code}: {resp.text[:200]}")
                data = resp.json()
                if "jwt" not in data:
                    raise TuGraphError(f"登录响应缺少 jwt: {str(data)[:200]}")
                self.jwt = data["jwt"]
                return
            except (requests.RequestException, TuGraphError) as exc:
                last = exc
                time.sleep(1.5 * (attempt + 1))
        raise TuGraphError(f"无法连接 TuGraph {self.url}: {last}")

    def _post(self, path: str, payload: dict) -> dict:
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if self.jwt:
            headers["Authorization"] = f"Bearer {self.jwt}"
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = self.session.post(
                    self.url + path,
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers=headers,
                    timeout=self.timeout,
                )
                if resp.status_code == 401:
                    self.login()
                    headers["Authorization"] = f"Bearer {self.jwt}"
                    continue
                try:
                    data = resp.json()
                except ValueError:
                    raise TuGraphError(f"TuGraph 返回非 JSON (HTTP {resp.status_code}): {resp.text[:200]}")
                if resp.status_code >= 400 or "error_message" in data:
                    raise TuGraphError(data.get("error_message") or f"HTTP {resp.status_code}")
                return data
            except requests.RequestException as exc:
                last = exc
                time.sleep(1.0 * (attempt + 1))
        raise TuGraphError(f"请求 TuGraph 失败: {last}")

    # -- 查询 -------------------------------------------------------------- #
    def query(self, script: str, graph: str | None = None) -> dict:
        return self._post("/cypher", {"script": script, "graph": graph or self.graph})

    def rows(self, script: str, graph: str | None = None) -> list[list[Any]]:
        return self.query(script, graph).get("result", [])

    def scalar(self, script: str, graph: str | None = None) -> Any:
        rows = self.rows(script, graph)
        return rows[0][0] if rows else None

    def execute_many(self, statements: Iterable[str], graph: str | None = None,
                     progress: bool = False) -> int:
        """逐条执行（TuGraph REST 一次只接受一条语句）。返回成功条数。"""
        count = 0
        total = 0
        for stmt in statements:
            self.query(stmt, graph)
            count += 1
            total += 1
            if progress and total % 500 == 0:
                print(f"    已写入 {total} 条 ...", flush=True)
        return count

    # -- 图 / Schema 管理 --------------------------------------------------- #
    def list_graphs(self) -> list[str]:
        return [row[0] for row in self.rows("CALL dbms.graph.listGraphs()", "default")]

    def graph_exists(self, graph: str | None = None) -> bool:
        return (graph or self.graph) in self.list_graphs()

    def create_graph(self, graph: str | None = None, description: str = "medical kg") -> None:
        g = graph or self.graph
        if g not in self.list_graphs():
            self.rows(f"CALL dbms.graph.createGraph({cypher_str(g)}, {cypher_str(description)}, 1)", "default")

    def delete_graph(self, graph: str | None = None) -> None:
        g = graph or self.graph
        if g in self.list_graphs():
            self.rows(f"CALL dbms.graph.deleteGraph({cypher_str(g)})", "default")

    def vertex_labels(self, graph: str | None = None) -> list[str]:
        return [row[0] for row in self.rows("CALL db.vertexLabels()", graph)]

    def edge_labels(self, graph: str | None = None) -> list[str]:
        return [row[0] for row in self.rows("CALL db.edgeLabels()", graph)]


def cypher_str(value: Any) -> str:
    """Cypher 字符串字面量（JSON 字符串，转义引号与反斜杠）。"""
    return json.dumps(str(value), ensure_ascii=False)


# --------------------------------------------------------------------------- #
# 大模型客户端（OpenAI 兼容）
# --------------------------------------------------------------------------- #
class LLMClient:
    def __init__(self, base_url: str | None = None, model: str | None = None,
                 api_key: str | None = None, timeout: int = 180):
        load_env()
        self.base_url = (base_url or env("LLM_BASE_URL", "http://127.0.0.1:8080/v1")).rstrip("/")
        self.model = model or env("LLM_MODEL", "qwen2.5-1.5b-instruct")
        self.api_key = api_key if api_key is not None else env("LLM_API_KEY")
        local = any(h in self.base_url for h in ("127.0.0.1", "localhost", "0.0.0.0"))
        self.session = requests.Session()
        self.session.trust_env = not local
        self.timeout = timeout
        self.stats = {"calls": 0, "failures": 0, "seconds": 0.0,
                      "prompt_tokens": 0, "completion_tokens": 0}

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 512,
             temperature: float = 0.0, response_format: dict | None = None,
             timeout: int | None = None, retries: int = 2) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            body["response_format"] = response_format
        last: Exception | None = None
        for attempt in range(retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self.session.post(self.base_url + "/chat/completions",
                                         data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                         headers=headers, timeout=timeout or self.timeout)
                elapsed = time.perf_counter() - t0
                if resp.status_code != 200:
                    raise RuntimeError(f"LLM HTTP {resp.status_code}: {resp.text[:200]}")
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage") or {}
                self.stats["calls"] += 1
                self.stats["seconds"] += elapsed
                self.stats["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                self.stats["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                return content
            except (requests.RequestException, RuntimeError, KeyError, ValueError) as exc:
                last = exc
                time.sleep(1.5 * (attempt + 1))
        self.stats["failures"] += 1
        raise RuntimeError(f"LLM 调用失败（{self.model} @ {self.base_url}）: {last}")


# --------------------------------------------------------------------------- #
# 文本 / JSON 工具
# --------------------------------------------------------------------------- #
def norm_text(value: Any) -> str:
    return unicodedata.normalize("NFKC", str(value or "")).strip()


def norm_name(value: Any) -> str:
    """实体名规范化：NFKC + 去除首尾空白/标点 + 压缩内部空白。"""
    text = norm_text(value)
    text = re.sub(r"\s+", "", text)
    text = text.strip("，。！？、；：,.!?;:()（）[]【】\"'“”‘’")
    return text


def split_sentences(text: str, min_len: int = 4) -> list[str]:
    parts = re.split(r"[。！？!?；;\n\r]+", norm_text(text))
    return [p.strip() for p in parts if len(p.strip()) >= min_len]


def extract_json(text: str) -> Any:
    """从模型输出中稳健解析 JSON（容忍 ```json 代码块与前后解释文字）。"""
    if text is None:
        raise ValueError("empty output")
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
    try:
        return json.loads(raw)
    except Exception:
        pass
    # 找第一个 { 或 [，再匹配到最后一个 } 或 ]
    starts = [i for i in (raw.find("{"), raw.find("[")) if i >= 0]
    if not starts:
        raise ValueError(f"no json found: {raw[:120]}")
    start = min(starts)
    for end in range(len(raw), start, -1):
        chunk = raw[start:end]
        if chunk[-1] not in "}]":
            continue
        try:
            return json.loads(chunk)
        except Exception:
            continue
    raise ValueError(f"invalid json: {raw[:160]}")


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str | os.PathLike, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_lexicon() -> dict:
    path = ROOT / "data" / "dictionary" / "lexicon.json"
    return json.loads(path.read_text(encoding="utf-8"))


def log(msg: str) -> None:
    print(msg, flush=True)


class NameNormalizer:
    """共享的实体规范化（知识融合阶段）：把同义写法归并到词典 canonical 名称。"""

    TYPE_PRIORITY = {"Symptom": 0, "Disease": 1, "Drug": 2, "Examination": 3}

    def __init__(self, lexicon: dict | None = None):
        lexicon = lexicon or load_lexicon()
        self.term_map: dict[str, tuple[str, str]] = {}
        for typ in sorted(lexicon["types"], key=lambda t: self.TYPE_PRIORITY.get(t, 9)):
            for canonical, aliases in lexicon["types"][typ].items():
                for surface in [canonical] + list(aliases):
                    s = norm_name(surface)
                    if s and s not in self.term_map:
                        self.term_map[s] = (canonical, typ)

    def normalize(self, name: str, typ: str | None = None) -> tuple[str, str | None]:
        s = norm_name(name)
        if s in self.term_map:
            return self.term_map[s]
        return s, typ
