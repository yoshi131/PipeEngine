"""
投機生成 (QSA verify M=2〜8)。サーバーの --mtp / --sam を指定したときだけ使う (既定オフ)。
ドラフト源は 2 つ: SAM (pipe2_sam、入力と生成済みの列の写し) と MTP (k=1)。併用時は SAM の候補があれば使い、なければ MTP、
どちらも無ければ通常の 1 トークン。
  - 出力するトークンは常に verify の argmax (通常生成と同じ貪欲の規則)。ドラフトが外れても確定する値は変わらない。
    ただし step と verify は別のカーネルなので、丸めの違いで通常生成と分岐することがある (M=2 の精度は同等と実測: spec §18.1)。
  - 使うのは temperature 0 かつ repeat_penalty ≤ 1 の要求だけ。要求の "speculative": false で通常生成を選べる。
  - 毎ラウンド verify の直後に commit するので、切断・stop・上限で抜けても確定待ちの窓は残らない。
  - MTP の KV: SAM が候補を出すときも、確定した行と次のトークンの位置を書く (次の verify が本体の h を上書きする前に)。
"""
import ctypes
from typing import Any, Callable, Dict, List

from pipe2_sam import MAX_DRAFT, MIN_MATCH, ContextSuffixAutomaton

ENV = ("PIPE2_MTP", "PIPE2_QSA_DECODE", "PIPE2_QSA_VERIFY")


def enable_env(environ, mtp: bool = True) -> None:
    """--mtp / --sam に必要な環境変数を立てる (DLL を読み込む前に呼ぶ)。明示的に別の値なら止める"""
    for k in (ENV if mtp else ENV[1:]):
        if environ.get(k) not in (None, "", "1"):
            raise ValueError(f"投機生成には {k}=1 が必要です (指定は {environ[k]})")
        environ[k] = "1"


MODES = {"none": (), "mtp": ("mtp",), "sam": ("sam",), "sam+mtp": ("sam", "mtp")}


def sources_for(q: Dict[str, Any], available, n_prompt: int) -> tuple:
    """この要求で使うドラフト源。available = サーバーで有効なもの。指定した源が無ければ ValueError"""
    want = q.get("speculative")
    if want is None or want is True:
        src = tuple(x for x in ("sam", "mtp") if x in available)
    elif want is False:
        src = ()
    else:
        src = MODES[want]
        missing = [x for x in src if x not in available]
        if missing:
            raise ValueError(f"このサーバーは {'・'.join(missing)} を有効にしていません")
    if q["temperature"] > 0.0 or q["repeat_penalty"] > 1.0 or n_prompt < 2:
        return ()
    return src


class MtpEngine:
    """Pipe2Wrapper に MTP と QSA verify の呼び出しを足す"""

    def __init__(self, wrapper, path: str = "", sam: bool = False):
        self.lib, self.h = wrapper.lib, wrapper.handle
        vp, ci = ctypes.c_void_p, ctypes.c_int
        ip = ctypes.POINTER(ci)
        try:
            for name, args in (("pipe2_mtp_load", [vp, ctypes.c_char_p, ci]), ("pipe2_mtp_config", [vp, ci, ci]),
                               ("pipe2_mtp_info", [vp, ci, vp]), ("pipe2_mtp_draft", [vp, ci, ci, ci, ci, ci, ip]),
                               ("pipe2_mtp_commit_and_draft", [vp, ip, ci, ci, ci, ci, ip]),
                               ("pipe2_qsa_verify_forced", [vp, ip, ci, ci, ip]), ("pipe2_qsa_verify_commit", [vp, ci]),
                               ("pipe2_qsa_verify_info", [vp, ci, ci, vp]),
                               ("pipe2_mtp_step", [vp, ci, ci, ci, ci, ci, ip])):
                fn = getattr(self.lib, name)
                fn.argtypes, fn.restype = args, ci
        except AttributeError as e:
            raise RuntimeError(f"この DLL には MTP の関数がありません (--dll を確認): {e}")
        if self.lib.pipe2_qsa_verify_info(self.h, 0, 0, None) != 1:
            raise RuntimeError("QSA verify が有効になっていません")
        if path and self.lib.pipe2_mtp_load(self.h, path.encode("utf-8"), 1) != 1:   # 1 = ファイル内のドラフト語彙を使う
            raise RuntimeError(f"MTP の読み込みに失敗: {path}")
        self.available = (("sam",) if sam else ()) + (("mtp",) if path else ())

    def prefill_hook(self, on: bool) -> None:   # 投機しない要求は MTP の KV の追いつきを省く
        self.lib.pipe2_mtp_config(self.h, 1, 1 if on else 0)

    def history_len(self) -> int:
        out = (ctypes.c_double * 3)()
        return int(out[0]) if self.lib.pipe2_mtp_info(self.h, 3, out) >= 0 else -1

    def write_kv(self, tok: int, pos: int, h_src: int, h_row: int) -> bool:   # MTP の KV だけを書く (FFN・ヘッドなし)
        return self.lib.pipe2_mtp_step(self.h, tok, pos, h_src, h_row, 1, None) == 0

    def verify(self, toks: List[int], pos: int) -> List[int]:
        m = len(toks)
        out = (ctypes.c_int * m)()
        rc = self.lib.pipe2_qsa_verify_forced(self.h, (ctypes.c_int * m)(*toks), m, pos, out)
        if rc != 0:
            raise RuntimeError(f"pipe2_qsa_verify_forced refused (pos={pos}, rc={rc})")
        return list(out)

    def commit(self, n: int) -> None:
        if self.lib.pipe2_qsa_verify_commit(self.h, n) != 0:
            raise RuntimeError(f"pipe2_qsa_verify_commit refused (n={n})")

    def draft(self, tok: int, pos: int, k: int) -> List[int]:   # h は prefill が保存した値 (h_src=3)
        out = (ctypes.c_int * k)()
        return list(out) if self.lib.pipe2_mtp_draft(self.h, tok, pos, 3, 0, k, out) == k else []

    def commit_and_draft(self, toks: List[int], pos0: int, n: int, bonus: int, k: int) -> List[int]:
        out = (ctypes.c_int * k)()
        r = self.lib.pipe2_mtp_commit_and_draft(self.h, (ctypes.c_int * len(toks))(*toks), pos0, n, bonus, k, out)
        return list(out) if r == k else []


class MtpSource:
    """MTP の候補と KV の維持。last = 直前の確定 (toks, pos0, n, bonus)。None = prefill の直後"""

    def __init__(self, mtp, k: int = 1):
        self.mtp, self.k = mtp, k

    def draft(self, t: int, pos: int, last) -> List[int]:
        if last is None:
            return self.mtp.draft(t, pos, self.k)
        return self.mtp.commit_and_draft(*last, self.k)

    def keep(self, t: int, pos: int, last) -> bool:
        """SAM が候補を出すとき: MTP は候補を作らず、確定した行と次のトークン t (位置 pos) の KV だけを書く"""
        if last is None:
            return self.mtp.write_kv(t, pos, 3, 0)
        toks, pos0, n, bonus = last
        return (all(self.mtp.write_kv(toks[i], pos0 + i, 1, i - 1) for i in range(1, n))
                and self.mtp.write_kv(bonus, pos0 + n, 1, n - 1))


def speculate(engine, spec, sources, history, first: int, pos: int, max_tokens: int, eos, emit: Callable[[int], None],
              cancelled: Callable[[], bool], max_ctx: int, min_match: int = MIN_MATCH,
              max_draft: int = MAX_DRAFT) -> Dict[str, Any]:
    """history = 入力済みの列 (長さ pos)、first = prefill の argmax (未入力)。EOS は出力しない。最大 max_tokens 個を emit する"""
    st: Dict[str, Any] = {"drafted": 0, "accepted": 0, "by_source": {}}
    if cancelled():  # prefill 中の切断なら SAM の構築も不要
        return st
    t, n_out, last = first, 0, None
    def put(x) -> bool:   # False = 終わり
        nonlocal n_out
        if x in eos or n_out >= max_tokens or cancelled():
            return False
        emit(x)
        n_out += 1
        return n_out < max_tokens

    if not put(t) or cancelled():
        return st
    # pos は増えるだけなので、最初から verify の余地がなければ SAM は不要。
    verify_limit = max_ctx - 4
    sam = ContextSuffixAutomaton(history) if "sam" in sources and pos < verify_limit else None
    mtp = MtpSource(spec) if "mtp" in sources else None
    if sam:
        sam.push(t)
    while not cancelled():
        room = min(7, verify_limit - pos)   # verify の窓は M ≤ 8、文脈の末尾は通常生成
        drafts, name = [], ""
        if sam and room >= 1:
            drafts = sam.propose(min(max_draft, room, max(1, max_tokens - n_out)), min_match)
            if drafts:
                name = "sam"
                if mtp and not mtp.keep(t, pos, last):
                    mtp = None             # MTP の履歴が欠けた: この要求では以後使わない
        if not drafts and mtp and room >= 1:
            drafts = mtp.draft(t, pos, last)[:room]
            if drafts:
                name = "mtp"
            else:
                mtp = None
        if cancelled():  # 候補作成・KV 書き込み中の切断。verify 開始後は必ず commit まで進める
            break
        if not drafts:                     # 通常の 1 トークン (併用時は MTP がある限りここへ来ない)
            t = engine.step(t, pos)
            pos, last, mtp = pos + 1, None, None
            if not put(t):
                break
            if sam and pos < verify_limit:
                sam.push(t)
            continue
        toks = [t] + drafts
        am = spec.verify(toks, pos)
        j = 0
        while j < len(drafts) and drafts[j] == am[j]:
            j += 1
        n, bonus = j + 1, am[j]
        spec.commit(n)
        st["drafted"] += len(drafts)
        st["accepted"] += j
        r = st["by_source"].setdefault(name, {"rounds": 0, "drafted": 0, "accepted": 0, "by_len": {}})
        r["rounds"] += 1
        r["drafted"] += len(drafts)
        r["accepted"] += j
        b = r["by_len"].setdefault(str(len(drafts)), [0, 0])   # 候補長ごとの [回数, 当たった数]
        b[0] += 1
        b[1] += j
        last, pos, t = (toks, pos, n, bonus), pos + n, bonus
        for x in toks[1:n] + [bonus]:
            if not put(x):
                return st
            if sam and pos < verify_limit:
                sam.push(x)
    return st
