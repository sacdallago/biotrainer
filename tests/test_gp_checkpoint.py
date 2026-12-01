import tempfile
import unittest

import torch
from biotrainer_core.data_classes import SequenceData

from biotrainer.training import BiotrainerModel
from biotrainer.training.inference import Inferencer

_WEIGHTS = torch.tensor([1.0, -2.0, 0.5, 3.0, -1.0])
_SET_RESIDUE = {"train": "M", "val": "K", "test": "G", "pred": "W"}


def _rows(
    prefix: str,
    n: int,
    set_name: str,
    generator: torch.Generator,
    labelled: bool = True,
):
    embeddings = torch.randn(n, len(_WEIGHTS), generator=generator)
    targets = embeddings @ _WEIGHTS
    return [
        SequenceData(
            seq_id=f"{prefix}{idx}",
            seq=_SET_RESIDUE[set_name] + "A" * (idx + 1),  # Unique across rows and sets
            embedding=embeddings[idx],
            attributes={
                "set": set_name,
                **({"target": str(targets[idx].item())} if labelled else {}),
            },
        )
        for idx in range(n)
    ]


class GPCheckpointTests(unittest.TestCase):
    def test_reloaded_gp_reproduces_training_predictions(self):
        """A GP checkpoint must carry its training data, otherwise a reload conditions on dummy rows"""
        generator = torch.Generator().manual_seed(0)
        input_data = [
            *_rows("train", 30, "train", generator),
            *_rows("val", 6, "val", generator),
            *_rows("test", 4, "test", generator),
            *_rows("pred", 8, "pred", generator, labelled=False),
        ]
        config = {
            "protocol": "sequence_to_value",
            "model_choice": "GP",
            "embedder_name": "one_hot_encoding",
            "num_epochs": 25,
            "patience": 25,
            "seed": 42,
        }
        with tempfile.TemporaryDirectory() as output_dir:
            result = BiotrainerModel().train(
                config={**config, "output_dir": output_dir}, input_data=input_data
            )

            inferencer, _ = Inferencer.from_training_result(result)
            pred_embeddings = {
                row.seq_id: row.embedding
                for row in input_data
                if row.seq_id.startswith("pred")
            }
            reloaded = inferencer.from_embeddings(
                pred_embeddings, scale_embeddings=False
            )

        expected = {
            prediction.seq_id: prediction.mcd_mean for prediction in result.predictions
        }
        self.assertEqual(set(expected), set(pred_embeddings))
        for prediction in reloaded.predictions:
            self.assertAlmostEqual(
                float(prediction.prediction), expected[prediction.seq_id], places=3
            )
