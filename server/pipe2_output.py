"""
生成テキスト (思考・ツール呼び出しのタグを残してデコードしたもの) を OpenAI 互換の欄に分ける。
ストリーミングも非ストリーミングも OutputParser を通す (非ストリーミングは全文を 1 回で与える) ので、最終内容は同じになる。
ツール呼び出しは、モデルが決めた書式を最後の </tool_call> まで生成し、宣言された関数名で、引数が崩れておらず、
必須の引数がそろい、tool_choice にも合うときだけ作る。それ以外は元の文字列のまま本文に残す (直したり補ったりしない)。
"""
import json
import math
import re
import uuid
from typing import Any, Dict, List, Optional

RE_TOOL_CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.DOTALL)
_RE_PARAM = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
_OPEN, _CLOSE, _TO, _TC, _FN = "<think>", "</think>", "<tool_call>", "</tool_call>", "<function="


def closed_tools(tools) -> set:
    """additionalProperties: false の関数 (宣言に無い引数を認めない)"""
    out = set()
    for t in tools or []:
        f = t.get("function", t) if isinstance(t, dict) else {}
        p = f.get("parameters") if isinstance(f, dict) else None
        if isinstance(p, dict) and p.get("additionalProperties") is False:
            out.add((f.get("name"), tuple((p.get("properties") or {}).keys())))
    return out


def type_ok(v: Any, kind: Optional[str]) -> bool:
    """宣言の型に合うか。型が 1 つに決まらない宣言は調べない"""
    if kind == "string":
        return isinstance(v, str)
    if kind == "boolean":
        return isinstance(v, bool)
    if kind == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if kind == "number":
        return (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, float) and math.isfinite(v))
    if kind == "array":
        return isinstance(v, list)
    if kind == "object":
        return isinstance(v, dict)
    if kind == "null":
        return v is None
    return True


def tool_schemas(tools) -> Dict[str, Dict[str, str]]:
    """関数名 → {引数名: 型}。型が 1 つの文字列で宣言されているものだけ"""
    out: Dict[str, Dict[str, str]] = {}
    for t in tools or []:
        f = t.get("function", t) if isinstance(t, dict) else {}
        props = ((f.get("parameters") or {}).get("properties") or {}) if isinstance(f, dict) else {}
        out[f.get("name")] = {k: v["type"] for k, v in props.items() if isinstance(v, dict) and isinstance(v.get("type"), str)}
    return out


def required_params(tools) -> Dict[str, List[str]]:
    """宣言された関数名 → 必須の引数名"""
    out: Dict[str, List[str]] = {}
    for t in tools or []:
        f = t.get("function", t) if isinstance(t, dict) else {}
        if isinstance(f, dict) and f.get("name"):
            out[f["name"]] = list((f.get("parameters") or {}).get("required") or [])
    return out


def allowed_tools(tools, tool_choice=None) -> Dict[str, List[str]]:
    """呼び出しとして認める関数名 (→ 必須の引数名)。tool_choice が不正なら ValueError"""
    declared = required_params(tools)
    if tool_choice in (None, "auto"):
        return declared
    if tool_choice == "none":
        return {}
    if tool_choice == "required":   # 生成を強制する手段はないので、auto と同じ扱い
        return declared
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        name = (tool_choice.get("function") or {}).get("name")
        if name in declared:
            return {name: declared[name]}
        raise ValueError(f"tool_choice の関数 {name!r} は tools に宣言されていません")
    raise ValueError(f"tool_choice が不正です: {tool_choice!r}")


def read_arguments(body: str, kinds: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """関数の中身を引数にする。引数の並び以外の文字がある、閉じ忘れ、同じ名前が 2 回、のどれかなら None"""
    args: Dict[str, Any] = {}
    pos = 0
    body = body.strip()
    while pos < len(body):
        p = _RE_PARAM.match(body, pos)
        if not p:
            return None
        k = p.group(1).strip()
        if k in args or "<parameter=" in p.group(2):   # 中に次の開きタグがある = 閉じ忘れ
            return None
        args[k] = _value(p.group(2).strip(), kinds.get(k))
        if not type_ok(args[k], kinds.get(k)):
            return None
        pos = p.end()
        while pos < len(body) and body[pos].isspace():
            pos += 1
    return args


def _value(text: str, kind: Optional[str]) -> Any:
    """モデルが書いた引数の文字列を、宣言された型に合わせて読む。読めないときは文字列のまま (値は作らない)"""
    if kind == "string":
        return text
    if kind == "boolean" and text.lower() in ("true", "false"):
        return text.lower() == "true"
    try:
        return json.loads(text)
    except Exception:
        return text


def _held(buf: str, tags) -> int:
    """buf の末尾が、いずれかのタグの書きかけになっている長さ"""
    for n in range(min(len(buf), max(map(len, tags)) - 1), 0, -1):
        if any(t.startswith(buf[-n:]) for t in tags):
            return n
    return 0


class _Field:
    """前後の空白を落としながら少しずつ出す (全文を strip() したのと同じ結果)"""
    def __init__(self, name: str):
        self.name, self.text, self.ws = name, "", ""

    def add(self, s: str, out: list):
        if not s:
            return
        s = self.ws + s
        body = s.rstrip()
        self.ws = s[len(body):]
        if not self.text:
            body = body.lstrip()
        if body:
            self.text += body
            out.append({self.name: body})


class OutputParser:
    def __init__(self, enable_thinking: bool, tools=None, tool_choice=None, parallel_tool_calls: bool = True):
        self.thinking = bool(enable_thinking)
        self.drop_tags = not enable_thinking   # 思考オフの本文に出た <think> タグは消す
        self.schemas = tool_schemas(tools)
        self.allowed = allowed_tools(tools, tool_choice)
        self.closed = dict(closed_tools(tools))
        self.parallel = parallel_tool_calls
        self.buf = ""
        self.reasoning = _Field("reasoning_content")
        self.content = _Field("content")
        self.tool_calls: List[Dict[str, Any]] = []

    def feed(self, text: str) -> List[Dict[str, Any]]:
        self.buf += text
        out: List[Dict[str, Any]] = []
        if self.thinking:
            i = self.buf.find(_CLOSE)
            if i < 0:
                k = len(self.buf) - _held(self.buf, (_OPEN, _CLOSE))
                self.reasoning.add(self.buf[:k].replace(_OPEN, ""), out)
                self.buf = self.buf[k:]
                return out
            self.reasoning.add(self.buf[:i].replace(_OPEN, ""), out)
            self.buf = self.buf[i + len(_CLOSE):]
            self.thinking = False
        self._body(out)
        return out

    def _body(self, out: list):
        tags = (_TO, _OPEN, _CLOSE) if self.drop_tags else (_TO,)
        while True:
            if self.drop_tags:
                self.buf = self.buf.replace(_OPEN, "").replace(_CLOSE, "")
            i = self.buf.find(_TO)
            if i < 0:
                k = len(self.buf) - _held(self.buf, tags)
                self.content.add(self.buf[:k], out)
                self.buf = self.buf[k:]
                return
            self.content.add(self.buf[:i], out)
            self.buf = self.buf[i:]
            rest = self.buf[len(_TO):].lstrip()
            if not (_FN.startswith(rest) or rest.startswith(_FN)):   # 決めた書式ではない → 本文
                self.content.add(_TO, out)
                self.buf = self.buf[len(_TO):]
                continue
            m = RE_TOOL_CALL.match(self.buf)
            if not m:
                return   # 閉じるまで持つ
            if not self._call(m, out):   # 認めない呼び出しは、まとめて元の文字列のまま本文へ (中を拾い直さない)
                self.content.add(m.group(0), out)
            self.buf = self.buf[m.end():]

    def _call(self, m, out: list) -> bool:
        name = m.group(1).strip()
        if name not in self.allowed:
            return False
        args = read_arguments(m.group(2), self.schemas.get(name, {}))
        if args is None or any(k not in args for k in self.allowed[name]):
            return False
        if name in self.closed and any(k not in self.closed[name] for k in args):
            return False
        if self.tool_calls and not self.parallel:
            return False
        call = {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        out.append({"tool_calls": [dict(index=len(self.tool_calls), **call)]})
        self.tool_calls.append(call)
        return True

    def finish(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if self.thinking:
            self.reasoning.add(self.buf, out)
            self.buf = ""
        while self.buf:   # 閉じなかった呼び出しは本文。その後ろに正しい呼び出しがあれば拾う
            if not self.buf.startswith(_TO):
                self.content.add(self.buf, out)
                break
            self.content.add(_TO, out)
            self.buf = self.buf[len(_TO):]
            self._body(out)
        self.buf = ""
        return out

    def message(self) -> Dict[str, Any]:
        c = self.content.text
        msg: Dict[str, Any] = {"role": "assistant", "content": c if (c or not self.tool_calls) else None}
        if self.reasoning.text:
            msg["reasoning_content"] = self.reasoning.text
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls
        return msg


def parse_assistant_output(raw_text: str, enable_thinking: bool, tools=None, tool_choice=None) -> Dict[str, Any]:
    p = OutputParser(enable_thinking, tools, tool_choice)
    p.feed(raw_text)
    p.finish()
    return p.message()


class StopCut:
    """stop 文字列で生成テキストを切る。思考 (</think> まで) は対象外。書きかけの一致は次の文字まで持つ"""
    def __init__(self, stops, enable_thinking: bool):
        self.stops = [s for s in stops or [] if s]
        self.thinking = bool(enable_thinking)
        self.buf = ""
        self.hit = False

    def feed(self, text: str) -> str:
        if self.hit:
            return ""
        if not self.stops:
            return text
        self.buf += text
        out = ""
        if self.thinking:
            i = self.buf.find(_CLOSE)
            if i < 0:
                k = len(self.buf) - _held(self.buf, (_CLOSE,))
                out, self.buf = self.buf[:k], self.buf[k:]
                return out
            out, self.buf = self.buf[:i + len(_CLOSE)], self.buf[i + len(_CLOSE):]
            self.thinking = False
        found = [i for i in (self.buf.find(s) for s in self.stops) if i >= 0]
        held_at = len(self.buf) - _held(self.buf, self.stops)
        if found and held_at >= min(found):
            self.hit = True
            out, self.buf = out + self.buf[:min(found)], ""
            return out
        k = held_at
        out, self.buf = out + self.buf[:k], self.buf[k:]
        return out

    def finish(self) -> str:
        out = "" if self.hit else self.buf
        if not self.hit and not self.thinking:
            found = [i for i in (out.find(s) for s in self.stops) if i >= 0]
            if found:
                out = out[:min(found)]
                self.hit = True
        self.buf = ""
        return out


def finish_reason(parser: OutputParser, n_gen: int, max_tokens: int) -> str:
    return "tool_calls" if parser.tool_calls else ("stop" if n_gen < max_tokens else "length")


def render_tool_calls(tool_calls) -> str:
    """履歴の assistant の tool_calls を、システム文で指定している書式に戻す"""
    out = []
    for tc in tool_calls:
        f = tc.get("function", tc)
        args = f.get("arguments") or {}
        if isinstance(args, str):
            args = json.loads(args)
        if not isinstance(args, dict):
            raise ValueError("tool_calls の arguments はオブジェクトにしてください")
        body = "".join("<parameter=%s>\n%s\n</parameter>\n" % (k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
                       for k, v in args.items())
        out.append("<tool_call>\n<function=%s>\n%s</function>\n</tool_call>" % (f["name"], body))
    return "\n".join(out)


def unsupported_part(messages) -> Optional[str]:
    """画像など、読めない種類の部品があればその種類を返す (黙って捨てない)"""
    for m in messages or []:
        c = m.get("content") if isinstance(m, dict) else None
        for p in c if isinstance(c, list) else []:
            if isinstance(p, dict) and p.get("type") not in (None, "text", "input_text"):
                return str(p.get("type"))
    return None
