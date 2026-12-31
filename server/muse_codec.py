"""CPU input adapter for the Muse Glimmer Inkling2 pack."""
import hashlib
import json
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer, Regex, models, pre_tokenizers as pre, decoders

ASSETS = {
    "chat_template.jinja": "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
    "merges.txt": "e935595488cc6907d88cc4498cd6dc6f3c4bdafb873d0391640b44327f5fddda",
    "token_type.json": "dd3c620b0fbaa9a04ecd67d26ed2f9796983990b05266748ae714c6266f49ebf",
    "tokenizer.json": "dd4a24f1b416b01fb2032375269c051b13760c993f55c090e6a745ff0ad2df49",
    "vocab.json": "be0aca617431b2c46733e65d0482d24f4f9bd0c3671f20bdce26371caad916d5",
}

# Unicode word boundaries for the o200k family.
suffix = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
lead = r"[^\r\n\p{L}\p{N}]?"
upper = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"
lower = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
pattern = "|".join([lead+upper+"*"+lower+"+"+suffix, lead+upper+"+"+lower+"*"+suffix,
                    r"\p{N}{1,3}", r" ?[^\s\p{L}\p{N}]+[\r\n/]*", r"\s*[\r\n]+", r"\s+(?!\S)", r"\s+"])


def reject(message):
    raise ValueError(message)


class Pack:
    def __init__(self, path):
        def read(name):
            data = (path / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != ASSETS[name]:
                reject(f"Unsupported standard Muse asset: {name}")
            return data.decode("utf8").replace("\r\n", "\n")
        meta = json.loads(read("tokenizer.json"))
        vocab = json.loads(read("vocab.json"))
        pairs = [tuple(line.split(" ")) for line in read("merges.txt").splitlines()]
        if (meta["pre"] != "inkling2" or meta["model"] != "gpt2" or meta["add_bos_token"]
                or len(pairs) != meta["n_merges"] or len(vocab) != meta["vocab_size"]
                or sorted(vocab.values()) != list(range(202048))
                or json.loads(read("token_type.json")) != [1]*200000 + [3]*2048
                or vocab.get("<|begin_of_text|>") != 200000 or vocab.get("<|end_of_text|>") != 200001):
            reject("Unsupported Muse tokenizer")
        self.engine = Tokenizer(models.BPE(vocab, pairs, ignore_merges=True))
        self.engine.pre_tokenizer = pre.Sequence([pre.Split(Regex(pattern), "isolated"),
                                                 pre.ByteLevel(add_prefix_space=False, use_regex=False)])
        self.engine.decoder = decoders.ByteLevel()
        self.engine.add_special_tokens([k for k, v in vocab.items() if v >= 200000])
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                          extensions=["jinja2.ext.loopcontrols"])
        env.globals.update(bos_token="<|begin_of_text|>", raise_exception=reject)
        source = read("chat_template.jinja").replace("{%- generation %}", "{%- if true %}").replace(
            "{%- endgeneration %}", "{%- endif %}")
        self.chat = env.from_string(source)

    def render(self, messages, reasoning_effort="low"):
        return self.chat.render(messages=messages, reasoning_effort=reasoning_effort,
                                add_generation_prompt=True, tools=None)

    def encode(self, text, *, parse_special):
        if not parse_special:
            reject("Expected rendered Muse prompt")
        return self.engine.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        if any(i < 0 or i >= 202048 for i in ids):
            reject("Invalid Muse token")
        return self.engine.decode(list(ids), skip_special_tokens=False)
