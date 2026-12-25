"""Offline checks for the DJI tokenizer. No checkpoint or CUDA device required."""

from pathlib import Path
import unittest

import numpy as np

from openpi.models.tokenizer import PALIGEMMA_TOKENIZER_PATHS
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.policies import boxuav_dji


@unittest.skipUnless(
    Path(PALIGEMMA_TOKENIZER_PATHS["dji"]).is_file(),
    "Local PaliGemma tokenizer is unavailable"
)
class OnboardVocabularyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = PaligemmaTokenizer(
            200,
            machine="dji"
        )
        cls.vocabulary = boxuav_dji.OnboardVocabulary(cls.tokenizer)

    def test_round_trip(self):
        # Mixed states cover all bins, the below-range -1 and the upper limit.
        self.assertEqual(
            self.vocabulary.rows.size,
            33
        )
        values = np.arange(
            -1,
            257
        ) / 128 - 1
        for prompt in boxuav_dji.PROMPTS:
            for value in values:
                tokens, mask = self.tokenizer.tokenize(
                    prompt,
                    np.array([value, -value, 0.0, -1.5])
                )
                mapped = self.vocabulary({"tokenized_prompt": tokens, "tokenized_prompt_mask": mask})
                np.testing.assert_array_equal(
                    self.vocabulary.rows[mapped["tokenized_prompt"]],
                    tokens
                )
                self.assertIs(
                    mapped["tokenized_prompt_mask"],
                    mask
                )

    def test_unknown_token_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "outside the onboard vocabulary"
        ):
            self.vocabulary({"tokenized_prompt": np.array([-1])})
