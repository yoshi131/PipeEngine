"""Bound the initial MUSE self channel without exposing it to clients."""


def generate(native, backend, codec, tokens, cap, tick, scope, settings, progress, clock, *, image_rows=()):
    extra = {"image_rows": image_rows} if image_rows else {}
    def run(prompt, count, callback):
        if callback is not None:
            return backend.stream_infer(prompt, count, tick, scope, settings, callback, **extra)
        if settings.sampling:
            return backend.sample(prompt, count, tick, scope, settings, **extra)
        if hasattr(type(backend), "infer"):
            return backend.infer(prompt, count, tick, scope, **extra)
        return native.generate(prompt, count, backend, tick, clock)

    budget = settings.reasoning_budget_tokens
    if not budget or budget >= cap:
        return run(tokens, cap, progress)

    # The generation prompt already ends with the assistant role.
    start = codec.tok.encode(" to=self<|message|>", parse_special=True)
    close = codec.tok.encode("<|eom|><|start|>assistant to=user<|message|>", parse_special=True)
    boundary = len(start) + budget
    if boundary + len(close) >= cap:
        return run(tokens, cap, progress)
    first = run(tokens, boundary, progress)
    if first["stop"] == "eos":
        return first
    prefix = list(first["ids"])
    raw = codec.tok.decode(prefix).lstrip()
    if raw.startswith("to=self<|message|>") and "<|eom|>" not in raw:
        prefix.extend(close)
    remaining = cap - len(prefix)
    if remaining <= 0:
        return first
    callback = None if progress is None else lambda ids: progress(prefix + ids)
    last = run(list(tokens) + prefix, remaining, callback)
    last["ids"] = prefix + last["ids"]
    last["decode_ms"] += first["decode_ms"] + last["seed_ms"]
    last["seed_ms"] = first["seed_ms"]
    return last
