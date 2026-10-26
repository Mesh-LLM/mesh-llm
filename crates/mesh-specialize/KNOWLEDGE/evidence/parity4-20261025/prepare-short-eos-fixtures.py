"""Prepare actual native-tokenizer short-answer fixtures; no inference or gate change."""
import hashlib
import json
from pathlib import Path

import jinja2
import tokenizers

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "short-eos-fixtures"
TOKENIZER = ROOT / "eos-tokenizer.json"
TEMPLATE = ROOT / "eos-chat-template.jinja"
EXPECTED_TOKENIZER = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"


def main():
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    if digest(TOKENIZER) != EXPECTED_TOKENIZER:
        raise ValueError("tokenizer differs from actual embedded model resource")
    tokenizer = tokenizers.Tokenizer.from_file(str(TOKENIZER))
    environment = jinja2.Environment(undefined=jinja2.StrictUndefined)
    template = environment.from_string(TEMPLATE.read_text())
    prompts = [
        ("ok", "Reply with exactly the word OK and nothing else."),
        ("digit", "What is two plus two? Reply with only the digit."),
        ("planet", "Name the planet we live on. Reply with one word and no punctuation."),
        ("yes", "Is water wet? Reply with only the word Yes."),
    ]
    OUTPUT.mkdir()
    records = []
    for name, text in prompts:
        rendered = template.render(
            messages=[{"role": "user", "content": text}],
            add_generation_prompt=True,
            enable_thinking=False,
            tools=None,
            add_vision_id=False,
        )
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        if not ids or ids[0] != 248045 or ids[-2:] != [248069, 271]:
            raise ValueError("unexpected native chat preparation framing")
        token_file = OUTPUT / f"{name}.txt"
        token_file.write_text(",".join(map(str, ids)))
        records.append({
            "name": name, "user_text": text, "rendered_prompt": rendered,
            "tokens": ids, "prompt_tokens": len(ids),
            "tokens_sha256_le_u32": hashlib.sha256(
                b"".join(token.to_bytes(4, "little") for token in ids)
            ).hexdigest(),
            "file_sha256": digest(token_file),
        })
    document = {
        "schema": "canonical-short-eos-fixtures-v1",
        "tokenizer_sha256": digest(TOKENIZER), "template_sha256": digest(TEMPLATE),
        "tokenizers_version": tokenizers.__version__, "jinja2_version": jinja2.__version__,
        "enable_thinking": False, "stop_tokens": [248044, 248046],
        "scope": "New prompt discovery; unchanged genuine midround EOS gate, not a passing scenario",
        "prompts": records,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps({"prepared": len(records), "lengths": [r["prompt_tokens"] for r in records]}))


if __name__ == "__main__":
    main()
