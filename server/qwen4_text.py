"""Built-in Qwen4 chat format for text turns. No model-supplied Python."""

EFFORTS = ("off", "low", "high", "xhigh")
CONTROL = {"<|endoftext|>": 248044, "<|im_start|>": 248045,
           "<|im_end|>": 248046, "<think>": 248068, "</think>": 248069}


def check_tokens(tok):
    if len(tok._mergeable_ranks) != 248044 or tok.enc.n_vocab != 248320:
        raise ValueError("Unexpected Qwen4 vocabulary")
    for marker, expected in CONTROL.items():
        if tok.tokenize_segment(marker, allow_special=True) != [expected]:
            raise ValueError(f"Unexpected Qwen4 control ID: {marker}")


def validate_options(body):
    options = body.get("chat_template_kwargs")
    if options is not None:
        if not isinstance(options, dict) or options.keys() - {"enable_thinking"}:
            raise ValueError("official_text accepts only chat_template_kwargs.enable_thinking")
        if "enable_thinking" in options and type(options["enable_thinking"]) is not bool:
            raise ValueError("enable_thinking must be boolean")
    value = body.get("reasoning_effort")
    if value is not None and (not isinstance(value, str) or value.strip().lower() not in (*EFFORTS, "none")):
        raise ValueError("Invalid reasoning_effort")
    if body.get("tools") or body.get("tool_choice") not in (None, "none"):
        raise ValueError("official_text does not support tools")


def parts(content, assistant):
    if isinstance(content, str):
        items = [content]
    elif isinstance(content, list) and all(
        isinstance(p, dict) and p.get("type") in ("text", "input_text")
        and isinstance(p.get("text"), str) for p in content
    ):
        items = [p["text"] for p in content]
    else:
        raise ValueError("Expected text content")
    if not any(s.strip() for s in items):
        raise ValueError("Empty message")
    if assistant:
        for i in range(len(items)):
            items[i] = items[i].lstrip()
            if items[i]:
                break
        for i in reversed(range(len(items))):
            items[i] = items[i].rstrip()
            if items[i]:
                break
    return items


def encode(tok, messages, enable_thinking, effort):
    if not enable_thinking:
        effort = "off"
    elif effort in (None, "off", "none"):
        effort = "high"
    if effort not in EFFORTS:
        raise ValueError("Invalid reasoning effort")
    ids = []

    def special(text):
        ids.extend(tok.tokenize_segment(text, allow_special=True))

    def literal(text):
        ids.extend(tok.tokenize_segment(text, allow_special=False))

    def turn(role, content, history=""):
        special(f"<|im_start|>{role}\n")
        if role == "assistant":
            special("<think>")
            literal(history.strip())
            special("</think>")
        for s in parts(content, role == "assistant"):
            literal(s)
        special("<|im_end|>\n")

    turn("system", f"Reasoning effort is set to {effort}.")
    expected = "user"
    for i, msg in enumerate(messages):
        role = msg.get("role")
        if role == "system" and i == 0:
            pass
        elif role == expected:
            expected = "assistant" if role == "user" else "user"
        else:
            raise ValueError("Expected optional system and alternating user/assistant messages")
        allowed = {"role", "content"}
        if role == "assistant":
            allowed.update(("reasoning_content", "reasoning"))
        if msg.keys() - allowed or ("reasoning_content" in msg and "reasoning" in msg):
            raise ValueError("Unsupported message fields for official_text")
        history = msg.get("reasoning_content", msg.get("reasoning"))
        if history is not None and not isinstance(history, str):
            raise ValueError("Expected text reasoning history")
        turn(role, msg.get("content"), history or "")
    if expected != "assistant":
        raise ValueError("Expected a final user turn")
    special("<|im_start|>assistant\n")
    special("<think>")
    if effort == "off":
        special("</think>")
    return ids
