# See notices/PolyStrata.txt for attribution and MIT terms.
"""
ContextSuffixAutomaton (SAM): 入力と生成済みのトークン列の「写し」を投機の候補にする。ホスト側だけで動く (VRAM・カーネルに触れない)。
PolyStrata の suffix_tree.hpp (MIT) の考え方を参考にした実装。
末尾の接尾辞の直近の以前の出現を覚え、一致長が min_match 以上なら、その続きを最大 max_draft 個提案する。
直近の出現位置は接尾辞リンクを 12 段まで更新する (長い列でも 1 トークンの追加が定数時間に近い)。
"""
from typing import Iterable, List

MIN_MATCH, MAX_DRAFT = 6, 7


class ContextSuffixAutomaton:
    def __init__(self, tokens: Iterable[int] = ()):
        self.tokens: List[int] = []
        self._len, self._link, self._last, self._next = [0], [-1], [-1], [{}]
        self._cur, self.match_len, self.match_pos = 0, 0, -1
        for t in tokens:
            self.push(t)

    def push(self, c: int) -> None:
        length, link, last, nxt = self._len, self._link, self._last, self._next
        pos = len(self.tokens)
        self.tokens.append(c)
        n = len(length)
        length.append(length[self._cur] + 1)
        link.append(0)
        last.append(pos)
        nxt.append({})
        p = self._cur
        while p >= 0 and c not in nxt[p]:
            nxt[p][c] = n
            p = link[p]
        mlen, mpos = 0, -1
        if p >= 0:
            q = nxt[p][c]
            mlen, mpos = length[p] + 1, last[q]
            if mlen == length[q]:
                link[n] = q
            else:
                cl = len(length)
                length.append(mlen)
                link.append(link[q])
                last.append(last[q])
                nxt.append(nxt[q].copy())
                while p >= 0 and nxt[p].get(c) == q:
                    nxt[p][c] = cl
                    p = link[p]
                link[q] = link[n] = cl
        up, hop = link[n], 0
        while up > 0 and hop < 12:
            last[up] = pos  # 既存状態とその複製の位置は今回の pos より前
            up, hop = link[up], hop + 1
        self._cur, self.match_len, self.match_pos = n, mlen, mpos

    def propose(self, max_draft: int = MAX_DRAFT, min_match: int = MIN_MATCH) -> List[int]:
        if max_draft < 1 or self.match_len < min_match or self.match_pos < 0:
            return []
        start = self.match_pos + 1
        n = min(max_draft, len(self.tokens) - 1 - start)
        return self.tokens[start:start + n] if n > 0 else []
