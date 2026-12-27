import json
import unittest

import toon_format
import tiktoken

from compare import SAMPLE_DATA, compare


class ComparisonTests(unittest.TestCase):
    def test_both_formats_round_trip_the_sample(self) -> None:
        result = compare(SAMPLE_DATA)

        self.assertEqual(json.loads(result.json_text), SAMPLE_DATA)
        self.assertEqual(toon_format.loads(result.toon_text), SAMPLE_DATA)

    def test_sample_token_counts_match_documented_comparison(self) -> None:
        result = compare(SAMPLE_DATA)

        self.assertEqual((result.json_tokens, result.toon_tokens), (57, 42))

    def test_byte_metrics_match_encoded_utf8(self) -> None:
        data = {"items": [{"label": "café"}, {"label": "東京"}]}
        result = compare(data)

        self.assertEqual(result.json_bytes, len(result.json_text.encode("utf-8")))
        self.assertEqual(result.toon_bytes, len(result.toon_text.encode("utf-8")))
        self.assertEqual(result.bytes_saved, result.json_bytes - result.toon_bytes)
        self.assertAlmostEqual(
            result.percent_saved,
            result.bytes_saved / result.json_bytes * 100,
        )
        tokenizer = tiktoken.get_encoding("o200k_base")
        self.assertEqual(result.json_tokens, len(tokenizer.encode(result.json_text)))
        self.assertEqual(result.toon_tokens, len(tokenizer.encode(result.toon_text)))
        self.assertEqual(result.tokens_saved, result.json_tokens - result.toon_tokens)

    def test_scalar_input_has_defined_percentage(self) -> None:
        result = compare(None)

        self.assertEqual(result.json_bytes, 4)
        self.assertEqual(result.percent_saved, result.bytes_saved / 4 * 100)


if __name__ == "__main__":
    unittest.main()
