"""
PipeEngine v2 OpenAI 互換 API サーバー
- ctypes で pipe2_core.dll を直接駆動
- /health, /v1/models, /v1/chat/completions (streaming / non-streaming)
"""
import argparse
import asyncio
import ctypes
import codecs
import json
import math
import os
import queue
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Dict, Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from pipe2_output import OutputParser, StopCut, allowed_tools, finish_reason, render_tool_calls, unsupported_part
import pipe2_spec

# CUDA DLL パス追加
_cuda = os.environ.get("CUDA_PATH")
CUDA_BIN = os.path.join(_cuda, "bin") if _cuda else ""
DLL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "bin")
_dirs = [CUDA_BIN, os.path.join(CUDA_BIN, "x64")] if CUDA_BIN else []
if not os.environ.get("PIPE2_NO_DEV_DLL_DIR"):
    _dirs.append(DLL_DIR)
_dll_handles = [os.add_dll_directory(d) for d in _dirs
                if os.name == "nt" and os.path.isabs(d) and os.path.isdir(d)]


class Pipe2Wrapper:
    def __init__(self, dll_path: str):
        self.lib = ctypes.CDLL(dll_path)
        self.lib.pipe2_create.restype = ctypes.c_void_p
        self.lib.pipe2_destroy.argtypes = [ctypes.c_void_p]
        self.lib.pipe2_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self.lib.pipe2_load.restype = ctypes.c_int
        self.lib.pipe2_reset.argtypes = [ctypes.c_void_p]
        self.lib.pipe2_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.pipe2_step.restype = ctypes.c_int
        self.lib.pipe2_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        self.lib.pipe2_prefill.restype = ctypes.c_int
        self.lib.pipe2_load_dflash2.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.pipe2_load_dflash2.restype = ctypes.c_int
        self.lib.pipe2_set_draft_vocab.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.lib.pipe2_set_draft_vocab.restype = ctypes.c_int
        self.lib.pipe2_set_sampling.argtypes = [
            ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_uint64
        ]
        self.lib.pipe2_set_sampling.restype = None
        self.lib.pipe2_generate_dflash2.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.pipe2_generate_dflash2.restype = ctypes.c_int
        self.lib.pipe2_init_parallel.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.pipe2_init_parallel.restype = ctypes.c_int
        self.lib.pipe2_reset_parallel.argtypes = [ctypes.c_void_p]
        self.lib.pipe2_reset_parallel_slot.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.pipe2_step_parallel.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)
        ]
        self.handle = self.lib.pipe2_create()
        self.lock = threading.Lock()
        self.loaded = False
        self.dflash2_loaded = False
        self.draft_len = 0
        self.n_par_slots = 0

    def load(self, pipe2_path: str, ple4_path: str, max_ctx: int = 32768) -> bool:
        ok = self.lib.pipe2_load(
            self.handle,
            pipe2_path.encode("utf-8"),
            ple4_path.encode("utf-8") if ple4_path else b"",
            max_ctx,
        )
        self.loaded = bool(ok)
        return self.loaded

    def reset(self):
        self.lib.pipe2_reset(self.handle)

    def step(self, token_id: int, pos: int) -> int:
        r = int(self.lib.pipe2_step(self.handle, token_id, pos))
        if r < 0:
            raise RuntimeError(f"pipe2_step refused (pos={pos})")
        return r

    def prefill(self, token_ids: List[int], start_pos: int = 0) -> int:
        arr = (ctypes.c_int * len(token_ids))(*token_ids)
        r = int(self.lib.pipe2_prefill(self.handle, arr, len(token_ids), start_pos))
        if r < 0:
            raise RuntimeError(f"pipe2_prefill refused (start={start_pos}, n={len(token_ids)})")
        return r

    def load_dflash2(self, df2_path: str, draft_len: int = 4) -> bool:
        ok = self.lib.pipe2_load_dflash2(self.handle, df2_path.encode("utf-8"))
        self.dflash2_loaded = bool(ok)
        self.draft_len = draft_len if self.dflash2_loaded else 0
        return self.dflash2_loaded

    def set_draft_vocab(self, ids: List[int]) -> bool:
        if not ids:
            return bool(self.lib.pipe2_set_draft_vocab(self.handle, None, 0))
        arr = (ctypes.c_int * len(ids))(*ids)
        return bool(self.lib.pipe2_set_draft_vocab(self.handle, arr, len(ids)))

    def set_sampling(self, temp: float = 0.0, top_p: float = 0.95, top_k: int = 20, repeat_penalty: float = 1.0, seed: int = 0):
        self.lib.pipe2_set_sampling(self.handle, float(temp), float(top_p), int(top_k), float(repeat_penalty), int(seed))

    def generate_dflash2(self, first_tok: int, start_pos: int, max_tokens: int, eos_ids: List[int], draft_len: int):
        eos_arr = (ctypes.c_int * len(eos_ids))(*eos_ids)
        out_arr = (ctypes.c_int * max(1, max_tokens))()
        drafted = ctypes.c_int(0)
        accepted = ctypes.c_int(0)
        n = int(self.lib.pipe2_generate_dflash2(
            self.handle, first_tok, start_pos, max_tokens,
            eos_arr, len(eos_ids), out_arr, draft_len,
            ctypes.byref(drafted), ctypes.byref(accepted),
        ))
        return [int(out_arr[i]) for i in range(n)], int(drafted.value), int(accepted.value)

    def init_parallel(self, n_slots: int = 8, slot_ctx: int = 8192) -> bool:
        ok = self.lib.pipe2_init_parallel(self.handle, n_slots, slot_ctx)
        if ok:
            self.n_par_slots = n_slots
            # 起動時に 1 回だけウォームアップして 8並列 CUDA Graph を事前キャプチャ
            z = (ctypes.c_int * n_slots)(*([0] * n_slots))
            o = (ctypes.c_int * n_slots)()
            self.lib.pipe2_step_parallel(self.handle, z, z, o)
            self.lib.pipe2_reset_parallel(self.handle)
        return bool(ok)

    def reset_parallel_slot(self, slot: int):
        self.lib.pipe2_reset_parallel_slot(self.handle, slot)

    def step_parallel(self, tok_ids: List[int], pos_ids: List[int]) -> List[int]:
        n = self.n_par_slots
        ta = (ctypes.c_int * n)(*tok_ids)
        pa = (ctypes.c_int * n)(*pos_ids)
        oa = (ctypes.c_int * n)()
        self.lib.pipe2_step_parallel(self.handle, ta, pa, oa)
        return [int(oa[i]) for i in range(n)]

    def close(self):
        if self.handle:
            self.lib.pipe2_destroy(self.handle)
            self.handle = None


class Qwen4Tokenizer:
    """tiktoken.model + tokenizer_config.json から直接ロード（外部依存ゼロ・高速起動）"""
    PAT_STR = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )

    def __init__(self, tok_dir: Optional[str], *, template: Optional[str] = None):
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        self.eos_ids = {248044, 248046}  # <|endoftext|>, <|im_end|>
        self.template = (template or os.environ.get("PIPE2_CHAT_TEMPLATE", "legacy")).strip().lower()
        self.enc = None
        self.special_ids = set()
        if not tok_dir or not os.path.isdir(tok_dir):
            if self.template == "official_text":
                raise ValueError("official_text requires --tokenizer-dir")
            return
        vocab_file = os.path.join(tok_dir, "tiktoken.model")
        cfg_file = os.path.join(tok_dir, "tokenizer_config.json")
        mergeable_ranks = load_tiktoken_bpe(vocab_file)
        known_specials: Dict[int, str] = {}
        if os.path.isfile(cfg_file):
            with open(cfg_file, encoding="utf-8") as config:
                cfg = json.load(config)
            for k, v in (cfg.get("added_tokens_decoder") or {}).items():
                known_specials[int(k)] = v.get("content", str(v)) if isinstance(v, dict) else str(v)
        first_special = len(mergeable_ranks)
        special_tokens = {
            known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
            for tid in range(first_special, first_special + 276)
        }
        self.special_ids = set(special_tokens.values())
        self._mergeable_ranks = mergeable_ranks
        self.enc = tiktoken.Encoding(
            name="qwen4",
            pat_str=self.PAT_STR,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        # 公式のチャット書式 (tokenizer フォルダの encoding_qwen4.py)。PIPE2_CHAT_TEMPLATE=official で使う。既定は従来の書式 (legacy)
        self._official = None
        if self.template == "official_text":
            from qwen4_text import check_tokens
            check_tokens(self)
        if self.template in ("official", "official_tools_offthink"):
            import importlib.util, sys as _sys
            spec = importlib.util.spec_from_file_location("pipe2_encoding_qwen4", os.path.join(tok_dir, "encoding_qwen4.py"))
            mod = importlib.util.module_from_spec(spec); _sys.modules["pipe2_encoding_qwen4"] = mod; spec.loader.exec_module(mod)
            self._official = mod.Qwen4ChatEncoder(self)
        print(f"[pipe2_server] チャット書式: {self.template}", flush=True)

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> List[int]:
        """公式の encoding_qwen4.py が使う入口 (allow_special=True で特殊トークンの文字列を制御トークンとして扱う)"""
        if allow_special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode(text, allowed_special=set(), disallowed_special=())

    def build_flash_vocab(self, target_size: int = 49152) -> List[int]:
        """FlashHead 用の頻出語彙 ID リストを構築 (英語/コード上位 + 日本語/CJK 優先 + 特殊トークン)"""
        ranks = getattr(self, "_mergeable_ranks", None)
        if not ranks or target_size <= 0:
            return []
        selected = set(self.eos_ids)
        for sid in self.special_ids:
            if sid < 248320:
                selected.add(sid)
        base_n = min(target_size * 2 // 3, 32768)
        for i in range(base_n):
            selected.add(i)
        cjk_ids = []
        other_ids = []
        for tok_bytes, tid in ranks.items():
            if tid in selected or tid >= 248320:
                continue
            try:
                s = tok_bytes.decode("utf-8")
                is_cjk = any((0x3000 <= ord(ch) <= 0x9FFF) or (0xFF00 <= ord(ch) <= 0xFFEF) for ch in s)
            except UnicodeDecodeError:
                is_cjk = False
            if is_cjk:
                cjk_ids.append(tid)
            else:
                other_ids.append(tid)
        cjk_ids.sort()
        need = target_size - len(selected)
        if need > 0:
            selected.update(cjk_ids[:need])
        need = target_size - len(selected)
        if need > 0:
            other_ids.sort()
            selected.update(other_ids[:need])
        return sorted(selected)[:target_size]

    def format_chat(
        self,
        messages: List[Dict[str, Any]],
        enable_thinking: bool = True,
        tools: Optional[List[Dict[str, Any]]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> List[int]:
        if self.template == "official_text":
            from qwen4_text import encode
            if tools:
                raise ValueError("official_text does not support tools")
            return encode(self, messages, enable_thinking, reasoning_effort)
        # Experimental: use Qwen4 formatting only for visible tools with thinking disabled.
        if self._official is not None and (
            self.template == "official" or (tools and not enable_thinking)
        ):
            eff = reasoning_effort if reasoning_effort in ("xhigh", "high", "low", "off") else None
            segs = self._official.encode(messages, tools or None, add_generation_prompt=True,
                                         enable_thinking=enable_thinking, reasoning_effort=eff)
            return self._official.to_tokens(segs)
        def text_content(content):
            if isinstance(content, list):
                return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
            return "" if content is None else str(content)

        parts = []
        sys_idx = 0 if (messages and messages[0].get("role") == "system") else -1
        sys_text = text_content(messages[0].get("content")) if sys_idx == 0 else ""

        if tools:
            tool_lines = [
                "# Tools\n",
                "You may call one or more functions to assist with the user query.\n",
                "You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
            ]
            for t in tools:
                if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
                    norm = t
                elif isinstance(t, dict) and "function" in t:
                    norm = {"type": "function", "function": t["function"]}
                else:
                    norm = {"type": "function", "function": t}
                tool_lines.append(json.dumps(norm, ensure_ascii=False))
            tool_lines.append(
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                "<tool_call>\n"
                "<function={function-name}>\n"
                "<parameter={parameter-name}>\n"
                "{parameter-value}\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>"
            )
            tools_block = "\n".join(tool_lines)
            sys_text = f"{sys_text}\n\n{tools_block}" if sys_text else tools_block

        if sys_text:
            parts.append(f"<|im_start|>system\n{sys_text}<|im_end|>\n")

        start_i = 1 if sys_idx == 0 else 0
        for m in messages[start_i:]:
            role = m.get("role", "user")
            content = m.get("content")
            content = text_content(content)
            if role == "assistant" and m.get("tool_calls"):   # 呼び出した事実を履歴に残す (無いと同じ呼び出しを繰り返す)
                calls = render_tool_calls(m["tool_calls"])
                content = f"{content}\n\n{calls}" if content else calls
            if role == "tool":
                parts.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

        if enable_thinking:
            parts.append("<|im_start|>assistant\n<think>\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        text = "".join(parts)
        return self.enc.encode(text, allowed_special="all") if self.enc else [9707]

    def decode(self, ids: List[int], keep_control: bool = False) -> str:
        if self.enc is None:
            return " ".join(str(x) for x in ids)
        if keep_control:
            # 思考・ツール呼び出し境界タグを保持してデコード
            keep_names = {"<think>", "</think>", "<tool_call>", "</tool_call>"}
            keep_ids = {tid for tok, tid in self.enc._special_tokens.items() if tok in keep_names}
            filtered = [i for i in ids if (i not in self.special_ids) or (i in keep_ids)]
            return self.enc.decode(filtered)
        filtered = [i for i in ids if i not in self.special_ids]
        return self.enc.decode(filtered)


def resolve_thinking(body: Dict[str, Any]) -> tuple:
    """HTTP 要求から (enable_thinking, reasoning_effort) を決める。none は off と同じに扱い、思考の有無を決める前に正規化する。
    優先順: chat_template_kwargs.enable_thinking > reasoning_effort > 既定 (思考オン)。
    矛盾する組み合わせ (思考オンで off、思考オフで low/high/xhigh) は思考の有無を優先し、effort は None (公式の既定) にする。"""
    eff = body.get("reasoning_effort")
    eff = eff.strip().lower() if isinstance(eff, str) else None
    if eff == "none":
        eff = "off"
    if eff not in ("xhigh", "high", "low", "off"):
        eff = None
    ctk = body.get("chat_template_kwargs") or {}
    if "enable_thinking" in ctk:
        think = bool(ctk["enable_thinking"])
    else:
        think = eff != "off"
    if think and eff == "off":
        eff = None
    if not think:
        eff = "off"
    return think, eff

def make_usage(n_prompt: int, n_gen: int) -> Dict[str, int]:
    return {"prompt_tokens": n_prompt, "completion_tokens": n_gen, "total_tokens": n_prompt + n_gen}


def make_timings(n_prompt: int, n_gen: int, pf_ms: float, gen_ms: float, drafted: int = 0, accepted: int = 0) -> Dict[str, Any]:
    t = {
        "prompt_n": n_prompt,
        "prompt_ms": round(pf_ms, 2),
        "prompt_per_second": round(n_prompt / max(pf_ms / 1000.0, 1e-6), 2),
        "predicted_n": n_gen,
        "predicted_ms": round(gen_ms, 2),
        "predicted_per_second": round(n_gen / (gen_ms / 1000.0), 2),
    }
    if drafted > 0:
        t["draft_total"] = drafted
        t["draft_accepted"] = accepted
        t["draft_accept_pct"] = round(100.0 * accepted / drafted, 1)
    return t



class IncrementalTextDecoder:
    """Decode token bytes incrementally while retaining partial UTF-8 and special-token rules."""
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace") if tokenizer.enc else None
        self.keep = ({tid for name, tid in tokenizer.enc._special_tokens.items()
                      if name in {"<think>", "</think>", "<tool_call>", "</tool_call>"}}
                     if tokenizer.enc else set())
        self.pending = ""
        self.ids = []
        self.sent = 0

    def feed(self, ids, final=False):
        if self.decoder is None:
            self.ids.extend(ids)
            text = self.tok.decode(self.ids, keep_control=True)
            if not final: text = text.rstrip("\ufffd")
            new = text[self.sent:]
            self.sent = max(self.sent, len(text))
            return new
        data = b"".join(self.tok.enc.decode_single_token_bytes(i) for i in ids
                        if i not in self.tok.special_ids or i in self.keep)
        text = self.pending + self.decoder.decode(data, final=final)
        if final:
            self.pending = ""
            return text
        clean = text.rstrip("\ufffd")
        self.pending = text[len(clean):]
        return clean

class ParallelBatcher:
    """固定 S スロットの連続バッチ処理ワーカー（CUDA Graph 1発で 8 本同時駆動！）"""
    def __init__(self, engine: Pipe2Wrapper, tokenizer: Qwen4Tokenizer, n_slots: int = 8):
        self.engine = engine
        self.tokenizer = tokenizer
        self.n_slots = n_slots
        self.q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self.slots: List[Optional[Dict[str, Any]]] = [None] * n_slots
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, prompt_ids: List[int], max_tokens: int) -> Dict[str, Any]:
        ev = threading.Event()
        req = {
            "prompt_ids": prompt_ids,
            "max_tokens": max_tokens,
            "pos": 0,
            "gen_ids": [],
            "next_tok": 0,
            "t0": 0.0,
            "t_pf": 0.0,
            "t_end": 0.0,
            "event": ev,
        }
        self.q.put(req)
        return req

    def _run(self):
        S = self.n_slots
        eos = self.tokenizer.eos_ids
        while True:
            active = sum(1 for s in self.slots if s is not None)
            if active == 0:
                first = self.q.get()
                first["t0"] = time.perf_counter()
                self.engine.reset_parallel_slot(0)
                self.slots[0] = first
                # 同時到着したリクエストを 2ms だけ待って束ねる
                time.sleep(0.002)
            # 空きスロットにキューから補充
            for i in range(S):
                if self.slots[i] is None:
                    try:
                        r = self.q.get_nowait()
                        r["t0"] = time.perf_counter()
                        self.engine.reset_parallel_slot(i)
                        self.slots[i] = r
                    except queue.Empty:
                        break

            toks = [0] * S
            poss = [0] * S
            for i, r in enumerate(self.slots):
                if r is None:
                    continue
                if r["pos"] < len(r["prompt_ids"]):
                    toks[i] = r["prompt_ids"][r["pos"]]
                else:
                    toks[i] = r["next_tok"]
                poss[i] = r["pos"]

            outs = self.engine.step_parallel(toks, poss)
            now = time.perf_counter()

            for i, r in enumerate(self.slots):
                if r is None:
                    continue
                p_len = len(r["prompt_ids"])
                if r["pos"] < p_len - 1:
                    r["pos"] += 1
                elif r["pos"] == p_len - 1:
                    r["pos"] += 1
                    r["t_pf"] = now
                    nxt = outs[i]
                    if nxt in eos or r["max_tokens"] <= 0:
                        r["t_end"] = now
                        r["event"].set()
                        self.slots[i] = None
                    else:
                        r["gen_ids"].append(nxt)
                        r["next_tok"] = nxt
                        if len(r["gen_ids"]) >= r["max_tokens"]:
                            r["t_end"] = now
                            r["event"].set()
                            self.slots[i] = None
                else:
                    r["pos"] += 1
                    nxt = outs[i]
                    if nxt in eos or len(r["gen_ids"]) >= r["max_tokens"]:
                        r["t_end"] = now
                        r["event"].set()
                        self.slots[i] = None
                    else:
                        r["gen_ids"].append(nxt)
                        r["next_tok"] = nxt
                        if len(r["gen_ids"]) >= r["max_tokens"]:
                            r["t_end"] = now
                            r["event"].set()
                            self.slots[i] = None


class BadRequest(Exception):
    def __init__(self, message: str, code: str = "invalid_request"):
        super().__init__(message)
        self.code = code


def _number(body, key, default, lo, hi, kind=float):
    v = body.get(key)
    if v is None:
        return default
    try:
        finite = math.isfinite(v) if isinstance(v, (int, float)) else False
    except OverflowError:
        finite = False
    if isinstance(v, bool) or not finite or (kind is int and v != int(v)):
        raise BadRequest(f"{key} は{'整数' if kind is int else '数'}にしてください: {v!r}")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise BadRequest(f"{key} が範囲外です: {v}")
    return kind(v)


def parse_request(body, default_temperature: float) -> Dict[str, Any]:
    if not isinstance(body, dict):
        raise BadRequest("本文は JSON のオブジェクトにしてください")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages は空でない配列にしてください")
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
            raise BadRequest("messages の各要素には role (system / developer / user / assistant / tool) が必要です")
        if not isinstance(m.get("content"), (str, list, type(None))):
            raise BadRequest("content は文字列か部品の配列にしてください")
    # 明示的なテキスト部品の内容が欠けていると、旧書式では空文字に化ける。
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if (isinstance(part, dict) and part.get("type") in ("text", "input_text")
                        and not isinstance(part.get("text"), str)):
                    raise BadRequest("テキスト部品の text は文字列にしてください")
    kind = unsupported_part(messages)
    if kind:
        raise BadRequest(f"このサーバーは画像・音声などの入力に対応していません (受け取った種類: {kind})。文字だけを送ってください。", "image_not_supported")
    for key in ("functions", "function_call", "logprobs", "top_logprobs"):
        if body.get(key):
            raise BadRequest(f"{key} には対応していません", "unsupported_parameter")
    if body.get("n") not in (None, 1):
        raise BadRequest("n は 1 だけに対応しています", "unsupported_parameter")
    fmt = body.get("response_format")
    if fmt not in (None, {}) and not (isinstance(fmt, dict) and fmt.get("type") == "text"):
        raise BadRequest("response_format (JSON の強制) には対応していません", "unsupported_parameter")
    stop = body.get("stop")
    if stop is None:
        stop = []
    stop = [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or len(stop) > 4 or not all(isinstance(s, str) for s in stop):
        raise BadRequest("stop は文字列か、4 個までの文字列の配列にしてください")
    tools = body.get("tools")
    if tools == []:
        tools = None
    if tools is not None and (not isinstance(tools, list) or not all(isinstance(x, dict) for x in tools)):
        raise BadRequest("tools は配列にしてください")
    # 応答生成中のパーサーも利用する構造を、ストリーム開始前に検証する。
    for tool in tools or []:
        function = tool.get("function", tool)
        if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
            raise BadRequest("tools の関数名が不正です", "invalid_tools")
        params = function.get("parameters")
        if params is not None and not isinstance(params, dict):
            raise BadRequest("tools の parameters はオブジェクトにしてください", "invalid_tools")
        if isinstance(params, dict):
            props = params.get("properties")
            required = params.get("required")
            if props is not None and not isinstance(props, dict):
                raise BadRequest("tools の properties はオブジェクトにしてください", "invalid_tools")
            if required is not None and (not isinstance(required, list) or not all(isinstance(x, str) for x in required)):
                raise BadRequest("tools の required は文字列の配列にしてください", "invalid_tools")
    stream_options = body.get("stream_options")
    if stream_options is not None and not isinstance(stream_options, dict):
        raise BadRequest("stream_options はオブジェクトにしてください")
    if stream_options and "include_usage" in stream_options and not isinstance(stream_options["include_usage"], bool):
        raise BadRequest("include_usage は真偽値にしてください")
    choice = body.get("tool_choice")
    try:
        allowed_tools(tools, choice)
    except (ValueError, AttributeError, TypeError) as e:
        raise BadRequest(str(e), "invalid_tool_choice")
    temperature = _number(body, "temperature", default_temperature, 0.0, 2.0)
    key = "max_completion_tokens" if body.get("max_completion_tokens") is not None else "max_tokens"
    messages = [dict(m, role="system") if m["role"] == "developer" else m for m in messages]
    speculative = body.get("speculative")   # --mtp / --sam のとき: false で通常生成、文字列で源を選ぶ
    if speculative is not None and not isinstance(speculative, bool) and speculative not in tuple(pipe2_spec.MODES):
        raise BadRequest('speculative は true・false・"none"・"mtp"・"sam"・"sam+mtp" のどれかにしてください')
    return {
        "speculative": speculative,
        "sam_min_match": _number(body, "sam_min_match", pipe2_spec.MIN_MATCH, 1, 64, int),
        "sam_max_draft": _number(body, "sam_max_draft", pipe2_spec.MAX_DRAFT, 1, 7, int),
        "messages": messages, "tools": tools, "tool_choice": choice, "stop": stop,
        "parallel_tool_calls": body.get("parallel_tool_calls") is not False,
        "max_tokens": _number(body, key, 1024, 1, None, int),
        "stream": bool(body.get("stream", False)),
        "include_usage": bool((stream_options or {}).get("include_usage")),
        "temperature": temperature,
        "top_p": _number(body, "top_p", 0.95, 0.0, 1.0),
        "top_k": _number(body, "top_k", 20, 0, 2147483647, int),
        "repeat_penalty": _number(body, "repeat_penalty", 1.0 if temperature <= 0.0 else 1.05, 0.0, 3.4028234663852886e38),
        "seed": _number(body, "seed", 0, -(2**63), 2**64 - 1, int),
    }


def create_app(engine: Pipe2Wrapper, tokenizer: Qwen4Tokenizer, model_alias: str, batcher: Optional[ParallelBatcher] = None,
               default_temperature: float = 0.7, max_ctx: int = 32768, max_queue: int = 8, spec=None, default_spec=None) -> FastAPI:
    app = FastAPI(title="PipeEngine v2")
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipe2-gen")   # 単発: エンジンを使うのはこの 1 本だけ (順番に処理)
    waiting = [0]   # 受け付けて終わっていない要求の数 (イベントループだけが触る)
    if batcher is not None:   # まとめ処理は従来どおり枠の数より多くを待たせる (8P で同時 16 件が 429 にならないように)
        max_queue = max(max_queue, batcher.n_slots * 4)

    def error(status: int, message: str, code: str, kind: str = "invalid_request_error", headers=None):
        return JSONResponse({"error": {"message": message, "type": kind, "code": code}}, status_code=status, headers=headers)

    @app.get("/health")
    def health():
        return {"status": "ok" if engine.loaded else "loading", "loaded": engine.loaded}

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [{"id": model_alias, "object": "model", "owned_by": "pipeengine-v2", "context_length": max_ctx}],
        }

    def generate(prompt_ids, q, cancel: threading.Event, emit) -> Dict[str, Any]:
        """生成の本体。emit(token) は 1 トークンごと。cancel が立てば次のトークンの前で止まる (prefill と draft の生成は途中で止められない)"""
        st = {"drafted": 0, "accepted": 0, "pf_ms": 1e-3, "gen_ms": 1e-3}
        if cancel.is_set():   # 順番を待つ間に切断された
            return st
        with engine.lock:
            engine.reset()
            engine.set_sampling(q["temperature"], q["top_p"], q["top_k"], q["repeat_penalty"], q["seed"])
            src = ()
            if spec is not None:
                src = pipe2_spec.sources_for(q, spec.available, len(prompt_ids))
                if "mtp" in spec.available:
                    spec.prefill_hook("mtp" in src)
            t0 = time.perf_counter()
            nxt = engine.prefill(prompt_ids, 0)
            pos = len(prompt_ids)
            t_pf = time.perf_counter()
            if "mtp" in src and spec.history_len() != len(prompt_ids):
                print(f"[pipe2_server] MTP の履歴が揃わないので MTP は使わない ({spec.history_len()} != {len(prompt_ids)})", flush=True)
                src = tuple(x for x in src if x != "mtp")
            if src:
                st.update(pipe2_spec.speculate(engine, spec, src, prompt_ids, nxt, pos, q["max_tokens"], tokenizer.eos_ids,
                                               emit, cancel.is_set, max_ctx, q["sam_min_match"], q["sam_max_draft"]))
                st["speculative"] = "+".join(src)
            elif engine.dflash2_loaded and engine.draft_len > 0:
                ids, st["drafted"], st["accepted"] = engine.generate_dflash2(
                    nxt, pos, q["max_tokens"], sorted(tokenizer.eos_ids), engine.draft_len
                )
                # DFlash2 already returned all IDs. Queue them in one callback
                # for non-streaming requests; retain the same timed interval.
                if not q["stream"] and os.getenv("PIPE2_DF2_BATCH_EMIT") == "1":
                    emit(list(ids))
                else:
                    for i in ids:
                        emit(i)
            else:
                for i in range(q["max_tokens"]):
                    if nxt in tokenizer.eos_ids or cancel.is_set():
                        break
                    emit(nxt)
                    if i + 1 == q["max_tokens"]:
                        break  # No next token is needed. Each request resets the engine.
                    nxt = engine.step(nxt, pos)
                    pos += 1
            st["pf_ms"] = (t_pf - t0) * 1000.0
            st["gen_ms"] = max((time.perf_counter() - t_pf) * 1000.0, 1e-3)
        return st

    def generate_batched(prompt_ids, q, cancel, emit) -> Dict[str, Any]:   # --parallel > 1 (PIPE2:8P): 従来どおりまとめて生成
        r = batcher.submit(prompt_ids, q["max_tokens"])
        r["event"].wait()
        for i in r["gen_ids"]:
            emit(i)
        return {"drafted": 0, "accepted": 0, "pf_ms": max((r["t_pf"] - r["t0"]) * 1000.0, 1e-3),
                "gen_ms": max((r["t_end"] - r["t_pf"]) * 1000.0, 1e-3)}

    async def run(req: Request, prompt_ids, q, enable_thinking):
        """生成しながら ("delta", 欄) を順に返し、最後に ("end", 集計) か ("error", 文) を返す。切断されたら生成を止める"""
        loop = asyncio.get_running_loop()
        box: "asyncio.Queue" = asyncio.Queue()
        cancel = threading.Event()
        parser = OutputParser(enable_thinking, q["tools"], q["tool_choice"], q["parallel_tool_calls"])
        cut = StopCut(q["stop"], enable_thinking)
        gen_ids: List[int] = []
        decoder = IncrementalTextDecoder(tokenizer)
        decoded_count = 0

        def put(*item):
            loop.call_soon_threadsafe(box.put_nowait, item)

        def job():
            try:
                fn = generate if batcher is None else generate_batched
                put("done", fn(prompt_ids, q, cancel, lambda i: put("tok", i)))
            except Exception as e:   # エンジンの失敗でサーバーは止めない
                print(f"[pipe2_server] 生成の失敗: {e!r}", flush=True)
                put("fail", str(e)[:300])

        def parse(final: bool):
            nonlocal decoded_count
            new = decoder.feed(gen_ids[decoded_count:], final=final)
            decoded_count = len(gen_ids)
            new = cut.feed(new) + (cut.finish() if final else "")
            if cut.hit:
                cancel.set()
            return parser.feed(new) if new else []

        loop.run_in_executor(worker if batcher is None else None, job)
        checked = time.perf_counter()
        try:
            while True:
                try:
                    items = [await asyncio.wait_for(box.get(), 0.2)]
                except asyncio.TimeoutError:
                    items = []
                while not box.empty():
                    items.append(box.get_nowait())
                if not items or time.perf_counter() - checked > 0.2:
                    checked = time.perf_counter()
                    if await req.is_disconnected():
                        return
                end = None
                fresh = False
                for kind, value in items:
                    if kind == "tok":
                        if isinstance(value, list):
                            gen_ids.extend(value)
                        else:
                            gen_ids.append(value)
                        fresh = True
                    else:
                        end = (kind, value)
                if fresh and not cut.hit:
                    for d in parse(False):
                        yield "delta", d
                if end and end[0] == "fail":
                    yield "error", end[1]
                    return
                if end:
                    for d in parse(True) + parser.finish():
                        yield "delta", d
                    st = end[1]
                    n_prompt, n_gen = len(prompt_ids), len(gen_ids)
                    reason = "stop" if cut.hit and not parser.tool_calls else finish_reason(parser, n_gen, q["max_tokens"])
                    timings = make_timings(n_prompt, n_gen, st["pf_ms"], st["gen_ms"], st["drafted"], st["accepted"])
                    if st.get("speculative"):
                        timings["speculative"] = st["speculative"]
                        timings["spec_by_source"] = st["by_source"]
                    yield "end", {"message": parser.message(), "finish_reason": reason, "gen_ids": gen_ids,
                                  "usage": make_usage(n_prompt, n_gen),
                                  "timings": timings}
                    return
        finally:
            cancel.set()

    @app.post("/v1/chat/completions")
    async def chat_completions(req: Request):
        try:
            body = await req.json()
        except Exception:
            return error(400, "本文が JSON として読めません", "invalid_json")
        try:
            q = parse_request(body, default_temperature)
            if q["speculative"] is None:
                q["speculative"] = default_spec
        except BadRequest as e:
            return error(400, str(e), e.code)
        if getattr(tokenizer, "template", None) == "official_text":
            from qwen4_text import validate_options
            try:
                validate_options(body)
            except ValueError as exc:
                return error(400, str(exc), "unsupported_parameter")
        enable_thinking, effort = resolve_thinking(body)
        # tool_choice: none は道具の説明自体を渡さない。関数名の指定はその関数だけを渡す (生成の強制はできない)
        shown = q["tools"]
        if q["tool_choice"] == "none":
            shown = None
        elif isinstance(q["tool_choice"], dict):
            name = q["tool_choice"]["function"]["name"]
            shown = [x for x in shown if x.get("function", x).get("name") == name]
        try:
            prompt_ids = tokenizer.format_chat(q["messages"], enable_thinking=enable_thinking, tools=shown,
                                               reasoning_effort=effort)   # effort は公式の書式でだけ使う
        except (ValueError, KeyError, TypeError) as e:
            return error(400, f"メッセージを組み立てられません: {e}", "invalid_messages")
        if len(prompt_ids) >= max_ctx:
            return error(400, f"入力が長すぎます: {len(prompt_ids)} トークン (上限 {max_ctx})", "context_length_exceeded")
        q["max_tokens"] = min(q["max_tokens"], max_ctx - len(prompt_ids))   # 上限を超える分は生成しない (finish_reason は length)
        try:
            pipe2_spec.sources_for(q, spec.available if spec else (), len(prompt_ids))
        except ValueError as e:
            return error(400, str(e), "unsupported_parameter")
        if waiting[0] >= max_queue:
            return error(429, "待っている要求が多すぎます。少し待ってから送り直してください", "queue_full", "rate_limit", {"Retry-After": "5"})
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        waiting[0] += 1

        if not q["stream"]:
            try:
                async for kind, value in run(req, prompt_ids, q, enable_thinking):
                    if kind == "error":
                        return error(500, f"生成に失敗しました: {value}", "engine_error", "server_error")
                    if kind == "end":
                        extra = {"token_ids": {"prompt": list(map(int, prompt_ids)), "gen": list(map(int, value["gen_ids"]))}} if body.get("return_token_ids") else {}   # 診断用 (2026-12-13)
                        return JSONResponse({**extra, "id": cid, "object": "chat.completion", "created": created, "model": model_alias,
                                             "choices": [{"index": 0, "message": value["message"], "finish_reason": value["finish_reason"]}],
                                             "usage": value["usage"], "timings": value["timings"]})
                return error(499, "切断されました", "cancelled")
            finally:
                waiting[0] -= 1

        def event(choices, **more):
            chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_alias, "choices": choices, **more}
            return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        released = False
        def release_slot():
            nonlocal released
            if not released:
                released = True
                waiting[0] -= 1

        class ReleasingStreamingResponse(StreamingResponse):
            async def __call__(self, scope, receive, send):
                try:
                    await super().__call__(scope, receive, send)
                finally:
                    release_slot()

        async def event_stream():
            try:
                yield event([{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}])
                async for kind, value in run(req, prompt_ids, q, enable_thinking):
                    if kind == "delta":
                        yield event([{"index": 0, "delta": value, "finish_reason": None}])
                    elif kind == "error":
                        yield f"data: {json.dumps({'error': {'message': value, 'type': 'server_error', 'code': 'engine_error'}}, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                    else:
                        yield event([{"index": 0, "delta": {}, "finish_reason": value["finish_reason"]}], timings=value["timings"])
                        if q["include_usage"]:
                            yield event([], usage=value["usage"])
                        yield "data: [DONE]\n\n"
            finally:
                release_slot()

        return ReleasingStreamingResponse(event_stream(), media_type="text/event-stream")

    return app


def main():
    app, args = build(None)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def build(argv):
    """引数からエンジンを読み込んで app を作る (実機確認の台本も同じ手順を使う)"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ple", default="")
    ap.add_argument("--dflash2", default="")
    ap.add_argument("--draft-len", type=int, default=2)
    ap.add_argument("--flash-vocab", type=int, default=0, help="0=auto (49152/32768), -1=disable")
    ap.add_argument("--tokenizer-dir", default="")
    ap.add_argument("--chat-template", choices=("legacy", "official_text", "official", "official_tools_offthink"),
                    help="Qwen4 chat format. Overrides PIPE2_CHAT_TEMPLATE (default legacy)")
    ap.add_argument("--dll", default=os.path.join(DLL_DIR, "pipe2_core.dll"))
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--slot-ctx", type=int, default=8192)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18082)
    ap.add_argument("--alias", default="qwen4-35b-a3b-pipe2")
    ap.add_argument("--default-temperature", type=float, default=float(os.environ.get("PIPE2_DEFAULT_TEMPERATURE") or 0.7),
                    help="要求に temperature が無いときの値。要求の指定が優先")
    ap.add_argument("--mtp", default="", help="MTP の重み (.pipe2mtp)。指定したときだけ投機生成 (既定オフ)")
    ap.add_argument("--sam", action="store_true", help="入力と生成済みの列の写しを投機する (既定オフ)")
    ap.add_argument("--default-spec", choices=tuple(pipe2_spec.MODES),
                    help="speculative 省略時の方式。未指定時は有効な全方式を使用")
    args = ap.parse_args(argv)
    if args.default_spec:
        missing = [name for name in pipe2_spec.MODES[args.default_spec] if not getattr(args, name)]
        if missing:
            ap.error("--default-spec に必要な設定がありません: " + " ".join("--" + x for x in missing))

    if args.mtp or args.sam:
        if args.parallel > 1 or args.dflash2:
            sys.exit("--mtp / --sam は --parallel と --dflash2 と一緒に使えません")
        if args.mtp and not os.path.isfile(args.mtp):
            sys.exit(f"MTP の重みがありません: {args.mtp}")
        try:
            pipe2_spec.enable_env(os.environ, mtp=bool(args.mtp))
        except ValueError as e:
            sys.exit(str(e))
    template = args.chat_template or os.environ.get("PIPE2_CHAT_TEMPLATE", "legacy").strip().lower()
    tok = None
    if template == "official_text":
        tok = Qwen4Tokenizer(args.tokenizer_dir, template=template)
    eng = Pipe2Wrapper(args.dll)
    load_ctx = 64 if args.parallel > 1 else args.max_ctx
    if not eng.load(args.model, args.ple, load_ctx):
        sys.exit(1)
    if tok is None:
        tok = Qwen4Tokenizer(args.tokenizer_dir, template=template)
    batcher = None
    if args.parallel > 1:
        if not eng.init_parallel(args.parallel, args.slot_ctx):
            sys.exit(1)
        batcher = ParallelBatcher(eng, tok, args.parallel)
    elif args.dflash2 and os.path.isfile(args.dflash2) and args.draft_len > 0:
        if eng.load_dflash2(args.dflash2, args.draft_len) and args.flash_vocab >= 0:
            fv = args.flash_vocab
            if fv == 0:
                model_gb = os.path.getsize(args.model) / (1024 ** 3) if os.path.isfile(args.model) else 0.0
                fv = 32768 if model_gb > 13.2 else 49152
            vids = tok.build_flash_vocab(fv)
            if vids:
                eng.set_draft_vocab(vids)
    spec = pipe2_spec.MtpEngine(eng, args.mtp, args.sam) if args.mtp or args.sam else None
    app = create_app(eng, tok, args.alias, batcher=batcher, default_temperature=args.default_temperature,
                     max_ctx=args.slot_ctx if args.parallel > 1 else args.max_ctx, spec=spec, default_spec=args.default_spec)
    return app, args


if __name__ == "__main__":
    main()
