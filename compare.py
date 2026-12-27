"""Compare JSON and TOON encodings of the same JSON-compatible data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import toon_format
import tiktoken


SAMPLE_DATA: dict[str, Any] = {
    "users": [
        {"id": 1, "name": "Ada", "role": "admin", "active": True},
        {"id": 2, "name": "Lin", "role": "editor", "active": True},
        {"id": 3, "name": "Sam", "role": "viewer", "active": False},
    ],
    "source": "sample",
}


@dataclass(frozen=True)
class Comparison:
    json_text: str
    toon_text: str

    @property
    def json_bytes(self) -> int:
        return len(self.json_text.encode("utf-8"))

    @property
    def toon_bytes(self) -> int:
        return len(self.toon_text.encode("utf-8"))

    @property
    def bytes_saved(self) -> int:
        return self.json_bytes - self.toon_bytes

    @property
    def percent_saved(self) -> float:
        return self.bytes_saved / self.json_bytes * 100

    @property
    def json_tokens(self) -> int:
        return len(_TOKENIZER.encode(self.json_text))

    @property
    def toon_tokens(self) -> int:
        return len(_TOKENIZER.encode(self.toon_text))

    @property
    def tokens_saved(self) -> int:
        return self.json_tokens - self.toon_tokens

    @property
    def token_percent_saved(self) -> float:
        return self.tokens_saved / self.json_tokens * 100


_TOKENIZER = tiktoken.get_encoding("o200k_base")


def compare(data: Any) -> Comparison:
    """Serialize JSON-compatible data in both formats."""
    return Comparison(
        json_text=json.dumps(data, ensure_ascii=False, separators=(",", ":")),
        toon_text=toon_format.dumps(data),
    )


def main() -> None:
    result = compare(SAMPLE_DATA)
    json_round_trip = json.loads(result.json_text) == SAMPLE_DATA
    toon_round_trip = toon_format.loads(result.toon_text) == SAMPLE_DATA

    print("JSON")
    print(result.json_text)
    print("\nTOON")
    print(result.toon_text)
    print("Comparison (UTF-8 bytes; not tokenizer tokens)")
    print(f"  JSON:       {result.json_bytes}")
    print(f"  TOON:       {result.toon_bytes}")
    print(f"  Difference: {result.bytes_saved:+} bytes")
    print(f"  TOON size change: {-result.percent_saved:+.1f}% vs JSON")
    print("Prompt tokens (tiktoken o200k_base; GPT-4o tokenizer)")
    print(f"  JSON:       {result.json_tokens}")
    print(f"  TOON:       {result.toon_tokens}")
    print(f"  Difference: {result.tokens_saved:+} tokens")
    print(f"  TOON token change: {-result.token_percent_saved:+.1f}% vs JSON")
    print(f"  Round trip: JSON={json_round_trip}, TOON={toon_round_trip}")

    if not json_round_trip or not toon_round_trip:
        raise RuntimeError("A serialized value did not round-trip correctly.")


if __name__ == "__main__":
    main()
