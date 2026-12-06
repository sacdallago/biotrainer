import torch
import unittest
import numpy as np

from unittest import mock

from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

from biotrainer_core.utils.constants import STANDARD_AAS
from biotrainer.bioengineer.interfaces import BertLikeEngineer
from biotrainer.bioengineer.models import CustomBioEngineerModel, CustomBioEngineerModelWrapper
from biotrainer.shared import SequenceTooLongError
from biotrainer_core.data_classes import ZeroShotMethod
from biotrainer.bioengineer import BioEngineer, BioEngineerBaseline
from biotrainer.bioengineer.bioengineer_utils import MAX_CONTEXT_LENGTH, convert_cat_jac_to_contact_map

_BOS_TOKEN_ID = 0
_EOS_TOKEN_ID = 1
_REGISTER_TOKEN_ID = 2
_FIRST_AA_TOKEN_ID = 3
_MASK_TOKEN_ID = 25
_VOCAB_SIZE = 26

# One distinct logit row per token id. A lookup keeps the logits bit-identical whatever the input shape is,
# so the reference pass and the batched mutation passes can be compared for exact equality
_TOKEN_LOGITS = torch.sin(torch.arange(_VOCAB_SIZE).unsqueeze(-1) * (torch.arange(_VOCAB_SIZE) + 1.0))

_ACCELERATOR = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else None



class _DeterministicModel(torch.nn.Module):
    """ Model whose logits depend only on the token at a position, so that batching cannot change the result """

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        vocab = torch.arange(_VOCAB_SIZE, dtype=torch.float32).view(1, 1, -1)
        logits = torch.sin(input_ids.unsqueeze(-1).float() * (vocab + 1.0))
        return type("Output", (), {"logits": logits})


class _DeterministicEngineer(BertLikeEngineer):
    """ BertLikeEngineer over a deterministic model, to test masked-marginals without downloading weights """

    def __init__(self):
        super().__init__(name="deterministic", model=_DeterministicModel(), tokenizer=None,
                         device=torch.device("cpu"))

    @classmethod
    def detect(cls, embedder_name: str, device: torch.device):
        return None

    def _tokenize(self, batch: List[str], preprocess: Optional[bool] = False) -> Tuple[torch.Tensor, torch.Tensor]:
        token_ids = [[0] + [1 + (ord(aa) % 20) for aa in batch[0]] + [1]]
        tokenized_sequences = torch.tensor(token_ids)
        return tokenized_sequences, torch.ones_like(tokenized_sequences)

    def get_mask_token_id(self) -> Optional[int]:
        return _MASK_TOKEN_ID

    def aa_to_idx(self) -> Dict[str, int]:
        return {}


class _LocalModel(torch.nn.Module):
    """ Logits at position p depend only on the token at p, so a mutation at residue i can only change
        the logits of residue i. Records every forward call so tests can assert on them. """

    def __init__(self):
        super().__init__()
        self.calls: List[torch.Tensor] = []

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        self.calls.append(input_ids.clone())
        return SimpleNamespace(logits=_TOKEN_LOGITS[input_ids])


class _Bf16LocalModel(_LocalModel):
    """ Returns the same logits in bfloat16, as a forward pass under bfloat16 autocast does """

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        outputs = super().forward(input_ids, attention_mask)
        return SimpleNamespace(logits=outputs.logits.to(torch.bfloat16))


class _NoBosEngineer(BertLikeEngineer):
    """ Tokenizes as residues + EOS + one register token: no BOS, both special tokens at the end.

    This is the nanoPLM shape and A1's silent-failure case - the special tokens still count to two, so
    the Jacobian reshape succeeds while the mutation columns are off by one.
    """

    def __init__(self, device: torch.device = torch.device("cpu")):
        # type(self).__name__ so a subclass's error messages name the subclass, not "no-bos"
        super().__init__(name=type(self).__name__, model=_LocalModel(), tokenizer=None, device=device)

    @classmethod
    def detect(cls, embedder_name: str, device: torch.device):
        return None

    def _tokenize(self, batch: List[str], preprocess: Optional[bool] = False) -> Tuple[torch.Tensor, torch.Tensor]:
        assert len(batch) == 1, "Test engineer tokenizes one sequence at a time"
        aa_to_idx = self.aa_to_idx()
        token_ids = [aa_to_idx[aa] for aa in batch[0]] + [_EOS_TOKEN_ID, _REGISTER_TOKEN_ID]
        tokenized = torch.tensor([token_ids])
        return tokenized, torch.ones_like(tokenized)

    def _strip_special_tokens(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor[:-2]  # Drop EOS and the register token, there is no BOS

    def get_mask_token_id(self) -> Optional[int]:
        return _MASK_TOKEN_ID

    def aa_to_idx(self) -> Dict[str, int]:
        return {aa: _FIRST_AA_TOKEN_ID + idx for idx, aa in enumerate(STANDARD_AAS)}


class _WrongStripEngineer(_NoBosEngineer):
    """ strip_special_tokens forgets the register token, so it disagrees with its own tokenizer """

    def _strip_special_tokens(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor[:-1]


class _MisplacedStripEngineer(_NoBosEngineer):
    """ strip_special_tokens keeps the right number of positions, but the wrong ones: on the no-BOS layout
        the inherited [1:-1] drops the first residue and keeps the EOS token """

    _strip_special_tokens = BertLikeEngineer._strip_special_tokens


class _ReorderingStripEngineer(_NoBosEngineer):
    """ strip_special_tokens keeps exactly the residue positions, but in reverse order """

    def _strip_special_tokens(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor[:-2].flip(0)


class _SplitEngineer(_NoBosEngineer):
    """ Tokenizes as BOS + first half + register + second half + EOS: the residue token positions are
        not contiguous, and strip_special_tokens is an index select instead of a slice """

    def _tokenize(self, batch: List[str], preprocess: Optional[bool] = False) -> Tuple[torch.Tensor, torch.Tensor]:
        assert len(batch) == 1, "Test engineer tokenizes one sequence at a time"
        aa_to_idx = self.aa_to_idx()
        residue_ids = [aa_to_idx[aa] for aa in batch[0]]
        half = len(residue_ids) // 2
        token_ids = ([_BOS_TOKEN_ID] + residue_ids[:half] + [_REGISTER_TOKEN_ID] + residue_ids[half:] +
                     [_EOS_TOKEN_ID])
        tokenized = torch.tensor([token_ids])
        return tokenized, torch.ones_like(tokenized)

    def _strip_special_tokens(self, tensor: torch.Tensor) -> torch.Tensor:
        half = (tensor.shape[0] - 3) // 2  # n_tokens = BOS + L residues + register + EOS
        keep = list(range(1, half + 1)) + list(range(half + 2, tensor.shape[0] - 1))
        return tensor[torch.tensor(keep)]


class _ShortContextEngineer(_NoBosEngineer):
    """ A model with a tiny context, so the length guard can be tested without a 1000-residue sequence """

    def max_context_length(self) -> int:
        return 8


class _StandardEngineer(_NoBosEngineer):
    """ Tokenizes as BOS + residues + EOS: the layout every real in-repo engineer uses """

    # Deliberately the inherited default ([1:-1]), not _NoBosEngineer's trailing-two variant
    _strip_special_tokens = BertLikeEngineer._strip_special_tokens

    def _tokenize(self, batch: List[str], preprocess: Optional[bool] = False) -> Tuple[torch.Tensor, torch.Tensor]:
        assert len(batch) == 1, "Test engineer tokenizes one sequence at a time"
        aa_to_idx = self.aa_to_idx()
        token_ids = [_BOS_TOKEN_ID] + [aa_to_idx[aa] for aa in batch[0]] + [_EOS_TOKEN_ID]
        tokenized = torch.tensor([token_ids])
        return tokenized, torch.ones_like(tokenized)


class _Bf16Engineer(_StandardEngineer):
    """ The standard layout, but the model's logits come back in bfloat16 """

    def __init__(self, device: torch.device = torch.device("cpu")):
        super().__init__(device=device)
        self._model = _Bf16LocalModel()


class _LinearLocalModel(_LocalModel):
    """ Adds a linear layer on top of the lookup, so the logits change under fp16 and bf16 autocast """

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(_VOCAB_SIZE, _VOCAB_SIZE)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        logits = super().forward(input_ids, attention_mask).logits
        if not torch.is_autocast_enabled("cpu"):
            return SimpleNamespace(logits=self.linear(logits))
        # Rounds to the autocast dtype but multiplies in fp32: not every CPU has fp16 and bf16 matmul kernels
        dtype = torch.get_autocast_dtype("cpu")
        weight, bias = (param.to(dtype).float() for param in (self.linear.weight, self.linear.bias))
        with torch.autocast("cpu", enabled=False):
            logits = torch.nn.functional.linear(logits.to(dtype).float(), weight, bias)
        return SimpleNamespace(logits=logits.to(dtype))


class _MinimalCustomModel(CustomBioEngineerModel):
    """ A custom model that implements nothing but its name - only the context length is exercised here """

    # Overriding the remaining abstract hooks with None keeps the class instantiable without stub bodies
    supported_methods = run_model = strip_special_tokens = tokenize = get_mask_token_id = \
        preprocess_sequences = aa_to_idx = None

    def get_name(self) -> str:
        return "minimal-custom"


class _LongContextCustomModel(_MinimalCustomModel):
    """ A custom model whose context is not the ESM-style 1024 tokens """

    def max_context_length(self) -> int:
        return 2048


class BioEngineerTests(unittest.TestCase):
    error_tolerance = 0.01
    # No two consecutive residues are equal, so an off-by-one in the Jacobian is always visible
    jacobian_sequence = "MAGSMALMKQ"

    def test_masked_marginals_batching(self):
        """ Batched masked-marginals scoring must be equivalent to scoring one masked position at a time """
        engineer = _DeterministicEngineer()
        sequence = "MAGSMALMKQWERTYIPDFNHCV" * 3

        unbatched = engineer._get_masked_log_probabilities(sequence, batch_size=1)
        batched = engineer._get_masked_log_probabilities(sequence, batch_size=32)

        self.assertEqual(batched.shape, (len(sequence), _VOCAB_SIZE))
        self.assertTrue(torch.equal(batched, unbatched),
                        "Batched masked-marginals differ from the unbatched reference!")

    def test_baselines(self):
        """ Test BioEngineer baselines on protein gym dataset """
        dataset_path = Path("test_input_files/pgym/B2L11_HUMAN_Dutta_2010_binding-Mcl-1.csv")
        if not dataset_path.exists():
            dataset_path = Path("tests/") / dataset_path
            if not dataset_path.exists():
                raise FileNotFoundError(f"Dataset file {dataset_path} not found!")

        # Check all baselines and methods
        for baseline in BioEngineerBaseline:
            for method in ZeroShotMethod:
                if method == ZeroShotMethod.JACOBIAN_CONTACT:
                    continue
                bio_engineer = BioEngineer.from_baseline(baseline=baseline)
                if method not in bio_engineer.model_wrapper.supported_methods():
                    continue
                self.assertIsNotNone(bio_engineer.model_wrapper, f"Model wrapper for baseline {baseline} is None!")
                scores, ranking = bio_engineer.rank_pgym_dataset(dataset_file_path=dataset_path,
                                                                 method=method)
                self.assertTrue(len(scores) > 0)
                self.assertTrue(-1 <= ranking.scc.mean <= 1)
                self.assertTrue(0 <= ranking.ndcg.mean <= 1)

        # Check that baseline creation from name works
        bio_engineer = BioEngineer.from_name(name=BioEngineerBaseline.CONSTANT_BASELINE.name)
        scores, ranking = bio_engineer.rank_pgym_dataset(dataset_file_path=dataset_path,
                                                         method=ZeroShotMethod.WT_MARGINALS)
        self.assertTrue(len(scores) > 0)
        self.assertTrue(-1 <= ranking.scc.mean <= 1)
        self.assertTrue(0 <= ranking.ndcg.mean <= 1)

    def test_masked_marginals_only_masks_residue_positions(self):
        """ One forward per residue, each masking that residue - special tokens are never masked """
        engineer = _NoBosEngineer()
        sequence = "MAGSMALMKQ"

        log_probs = engineer._get_masked_log_probabilities(sequence, batch_size=1)

        self.assertEqual(tuple(log_probs.shape), (len(sequence), _VOCAB_SIZE))
        calls = engineer._model.calls
        self.assertEqual(len(calls), len(sequence),
                         "Special tokens were masked and scored, wasting a forward pass each!")
        for residue_index, call in enumerate(calls):
            masked_positions = (call[0] == _MASK_TOKEN_ID).nonzero().flatten().tolist()
            self.assertEqual(masked_positions, [residue_index],
                             f"Forward pass {residue_index} masked {masked_positions} instead")

    def test_masked_marginals_masks_the_residues_token_position(self):
        """ BOS + residues + EOS: the mask follows the residue's token position, not its sequence index.

        _NoBosEngineer cannot catch this - its residues start at token 0, so residue index and token
        position coincide and a loop over range(len(sequence)) would look correct.
        """
        engineer = _StandardEngineer()
        sequence = "MAGSMALMKQ"

        engineer._get_masked_log_probabilities(sequence, batch_size=1)

        calls = engineer._model.calls
        self.assertEqual(len(calls), len(sequence))
        for residue_index, call in enumerate(calls):
            masked_positions = (call[0] == _MASK_TOKEN_ID).nonzero().flatten().tolist()
            self.assertEqual(masked_positions, [residue_index + 1],  # +1 for the BOS token
                             f"Forward pass {residue_index} masked {masked_positions} instead")

    def test_masked_marginals_reads_the_masked_position_inside_the_window(self):
        """ Past WINDOW_SIZE tokens the forward pass only sees a window, so the row has to be read at i - start.

        _LocalModel's logits at position p depend only on the token at p, so every returned row must be the
        row of the mask token: a read at the wrong offset lands on a residue token and yields a different row.
        """
        engineer = _NoBosEngineer()
        sequence = self.jacobian_sequence * 110  # 1100 residues + 2 special tokens, past WINDOW_SIZE

        log_probs = engineer._get_masked_log_probabilities(sequence, batch_size=1)

        self.assertEqual(tuple(log_probs.shape), (len(sequence), _VOCAB_SIZE))
        calls = engineer._model.calls
        self.assertEqual(len(calls), len(sequence))
        # The width is get_optimal_window's model_window, i.e. MAX_CONTEXT_LENGTH, not WINDOW_SIZE
        self.assertEqual(calls[0].shape[1], MAX_CONTEXT_LENGTH, "The windowed path was not exercised!")

        masked_row = _TOKEN_LOGITS[_MASK_TOKEN_ID].log_softmax(dim=-1)
        misread = (log_probs != masked_row).any(dim=-1).nonzero().flatten().tolist()
        self.assertEqual(misread, [], "These rows were not read at the masked position of their window!")

    def test_masked_marginals_masks_non_contiguous_residue_positions(self):
        """ BOS + half + register + half + EOS: the mask has to skip the register token in the middle """
        engineer = _SplitEngineer()
        sequence = self.jacobian_sequence
        half = len(sequence) // 2

        log_probs = engineer._get_masked_log_probabilities(sequence, batch_size=1)

        self.assertEqual(tuple(log_probs.shape), (len(sequence), _VOCAB_SIZE))
        calls = engineer._model.calls
        self.assertEqual(len(calls), len(sequence))
        for residue_index, call in enumerate(calls):
            masked_positions = (call[0] == _MASK_TOKEN_ID).nonzero().flatten().tolist()
            # +1 for BOS, and one more once the register token in the middle has been passed
            expected = residue_index + 1 + (1 if residue_index >= half else 0)
            self.assertEqual(masked_positions, [expected],
                             f"Forward pass {residue_index} masked {masked_positions} instead")

    def test_wt_marginals_do_not_window_below_the_window_size(self):
        """ A model whose context is below WINDOW_SIZE must not enter the windowed path: windowing is
            hardcoded to WINDOW_SIZE tokens and crashes on anything shorter """
        engineer = _ShortContextEngineer()  # 8-token context, far below WINDOW_SIZE
        sequence = self.jacobian_sequence

        log_probs = engineer._get_log_probabilities(sequence)

        self.assertEqual(tuple(log_probs.shape), (len(sequence), _VOCAB_SIZE))

    def _assert_jacobian_is_aligned(self, engineer: BertLikeEngineer, sequence: str):
        """ Row i of the Jacobian must describe residue i, for any tokenizer layout.

        The discriminating assertion is the identity mutation: replacing residue i with itself reproduces the
        reference logits exactly, so that row of the Jacobian is all zeros - for any model, not just this fake
        one. If the mutation was written to the wrong token, the row for the wild-type amino acid is not zero.

        A locality check alone would NOT catch this bug: with residues + EOS + register, the write offset
        (n+1) and the read offset ([1:-1]) shift by the same amount and cancel on the diagonal.
        """
        jac = engineer._compute_categorical_jacobian(sequence, batch_size=8)

        seq_len = len(sequence)
        self.assertEqual(tuple(jac.shape), (seq_len, 20, seq_len, 20))
        for i, residue in enumerate(sequence):
            wt_index = STANDARD_AAS.index(residue)
            self.assertEqual(jac[i, wt_index].abs().max().item(), 0.0,
                             f"Jacobian row {i} is not aligned to residue {i} ({residue}): mutating it to "
                             f"itself changed the logits!")
            for aa_index in range(20):
                if aa_index == wt_index:
                    continue
                self.assertGreater(jac[i, aa_index, i].abs().max().item(), 0.0,
                                   f"Mutating residue {i} to {STANDARD_AAS[aa_index]} left its own logits "
                                   f"untouched!")

        # This fake model is local, so a mutation may never move another residue's logits
        for i in range(seq_len):
            for j in range(seq_len):
                if i == j:
                    continue
                self.assertEqual(jac[i, :, j, :].abs().max().item(), 0.0,
                                 f"Mutating residue {i} changed the logits of residue {j}!")

    def test_categorical_jacobian_is_aligned_to_the_right_residue(self):
        """ residues + EOS + register: both special tokens trailing, so a hardcoded [1:-1] misaligns """
        self._assert_jacobian_is_aligned(_NoBosEngineer(), self.jacobian_sequence)

    def test_categorical_jacobian_is_aligned_for_the_standard_layout(self):
        """ BOS + residues + EOS through the default strip_special_tokens: the layout real engineers use """
        self._assert_jacobian_is_aligned(_StandardEngineer(), self.jacobian_sequence)

    def test_categorical_jacobian_is_aligned_for_non_contiguous_residues(self):
        """ BOS + half + register + half + EOS: the residue positions are not a contiguous slice """
        self._assert_jacobian_is_aligned(_SplitEngineer(), self.jacobian_sequence)

    def test_categorical_jacobian_contact_map_for_bfloat16_logits(self):
        """ numpy() has no bfloat16 support, so the conversion to float64 has to happen inside torch """
        engineer = _Bf16Engineer()
        sequence = self.jacobian_sequence

        contact_map = engineer.zero_shot_contact_map_jacobian(sequence, batch_size=8)

        self.assertIsInstance(contact_map, np.ndarray)
        self.assertEqual(contact_map.shape, (len(sequence), len(sequence)))
        self.assertEqual(contact_map.dtype, np.float64)
        self.assertTrue(np.isfinite(contact_map).all(), "The contact map holds non-finite values!")

    def test_categorical_jacobian_in_fp32_is_unchanged(self):
        """ In fp32, the Jacobian is the plain fp32 difference of the mutated and reference logits """
        engineer = _StandardEngineer()
        sequence = self.jacobian_sequence
        aa_ids = torch.tensor(list(engineer.aa_to_idx().values()))

        jac = engineer._compute_categorical_jacobian(sequence, batch_size=8)

        expected = torch.zeros(len(sequence), 20, len(sequence), 20)
        for i, residue in enumerate(sequence):
            wt_id = engineer.aa_to_idx()[residue]
            expected[i, :, i, :] = _TOKEN_LOGITS[aa_ids][:, aa_ids] - _TOKEN_LOGITS[wt_id, aa_ids]
        self.assertTrue(torch.equal(jac, expected))

    def test_contact_map_jacobian_in_fp16_and_bf16_is_close_to_fp32(self):
        """ The fp16 and bf16 forward passes give a contact map close to, but not equal to, the fp32 one """
        torch.manual_seed(0)
        engineer = _StandardEngineer()
        engineer._model = _LinearLocalModel()
        sequence = self.jacobian_sequence
        # Autocast on the CPU, so the reduced precisions can be tested without a GPU
        with mock.patch("biotrainer.bioengineer.interfaces.base.is_device_cuda", return_value=True):
            contact_map_fp32 = engineer.zero_shot_contact_map_jacobian(sequence, batch_size=8,
                                                                       jacobian_precision="fp32")

            contact_maps = {}
            for precision in ["fp16", "bf16"]:
                with self.subTest(precision=precision):
                    contact_map = engineer.zero_shot_contact_map_jacobian(sequence, batch_size=8,
                                                                          jacobian_precision=precision)
                    contact_maps[precision] = contact_map

                    self.assertFalse(np.array_equal(contact_map, contact_map_fp32),
                                     f"The forward passes did not run in {precision}!")
                    np.testing.assert_allclose(contact_map, contact_map_fp32, rtol=0, atol=1e-2)
        self.assertFalse(np.array_equal(contact_maps["fp16"], contact_maps["bf16"]))

    def test_contact_map_jacobian_falls_back_to_fp32_for_a_non_finite_fp16_jacobian(self):
        """ A non-finite fp16 Jacobian is recomputed in fp32 with a warning, and the next protein tries fp16 again """
        from biotrainer.bioengineer.interfaces import base
        torch.manual_seed(0)
        engineer = _StandardEngineer()
        engineer._model = _LinearLocalModel()
        # Weights this large overflow fp16, but not fp32
        engineer._model.linear.weight.data.mul_(1e5)
        sequence = self.jacobian_sequence

        with mock.patch("biotrainer.bioengineer.interfaces.base.is_device_cuda", return_value=True):
            contact_map_fp32 = engineer.zero_shot_contact_map_jacobian(sequence, batch_size=8,
                                                                       jacobian_precision="fp32")
            with self.assertLogs(base.logger, level="WARNING") as logs:
                contact_map = engineer.zero_shot_contact_map_jacobian(sequence, batch_size=8)
                # Back to weights that do not overflow, so the next protein stays in fp16
                engineer._model.linear.weight.data.div_(1e5)
                next_contact_map = engineer.zero_shot_contact_map_jacobian(sequence[::-1], batch_size=8)
            next_contact_map_fp32 = engineer.zero_shot_contact_map_jacobian(sequence[::-1], batch_size=8,
                                                                            jacobian_precision="fp32")

        self.assertEqual(len(logs.records), 1)
        self.assertTrue(np.array_equal(contact_map, contact_map_fp32), "The fallback did not recompute in fp32!")
        self.assertFalse(np.array_equal(next_contact_map, next_contact_map_fp32), "The next protein did not try fp16!")

    def test_contact_map_jacobian_with_an_override_of_the_categorical_jacobian(self):
        """ A subclass overriding _compute_categorical_jacobian(sequence, batch_size), as nanoPLM does,
            must keep working through zero_shot_contact_map_jacobian """

        class _OverridingEngineer(_StandardEngineer):
            def _compute_categorical_jacobian(self, sequence: str, batch_size: int = 32) -> torch.Tensor:
                return super()._compute_categorical_jacobian(sequence, batch_size)

        sequence = self.jacobian_sequence
        contact_map = _OverridingEngineer().zero_shot_contact_map_jacobian(sequence, batch_size=8)
        self.assertEqual(contact_map.shape, (len(sequence), len(sequence)))

    def test_contact_map_jacobian_is_in_fp32_off_cuda(self):
        """ Off CUDA the contact map is computed in fp32, whatever jacobian_precision asks for """
        engineer = _StandardEngineer()
        engineer._model = _LinearLocalModel()
        contact_map_fp32 = engineer.zero_shot_contact_map_jacobian(self.jacobian_sequence, batch_size=8,
                                                                   jacobian_precision="fp32")
        contact_map = engineer.zero_shot_contact_map_jacobian(self.jacobian_sequence, batch_size=8,
                                                              jacobian_precision="fp16")
        self.assertTrue(np.array_equal(contact_map, contact_map_fp32))

    def test_contact_map_jacobian_rejects_an_unknown_precision(self):
        for jacobian_precision in ["fp8", "auto"]:
            with self.subTest(jacobian_precision=jacobian_precision):
                with self.assertRaises(ValueError):
                    _StandardEngineer().zero_shot_contact_map_jacobian(self.jacobian_sequence,
                                                                       jacobian_precision=jacobian_precision)

    def test_contact_map_conversion_matches_numpy_reference(self):
        """ Checks that the torch contact map conversion matches the numpy implementation it was ported from """
        jac = np.random.default_rng(42).normal(size=(12, 20, 12, 20))

        contact_map = convert_cat_jac_to_contact_map(torch.from_numpy(jac)).numpy()

        # The numpy implementation the conversion was ported from
        jac = (jac + jac.transpose(2, 3, 0, 1)) / 2
        for i in range(4):
            jac -= jac.mean(i, keepdims=True)
        contacts = np.sqrt(np.square(jac).sum((1, 3)))
        np.fill_diagonal(contacts, 0)
        a1 = contacts.sum(0, keepdims=True)
        a2 = contacts.sum(1, keepdims=True)
        contacts = contacts - (a1 * a2) / contacts.sum()
        np.fill_diagonal(contacts, 0)
        np.testing.assert_allclose(contact_map, contacts, rtol=0, atol=1e-10)

    def test_categorical_jacobian_rejects_misplaced_strip_special_tokens(self):
        """ The right number of positions taken from the wrong places must fail as loudly as the wrong count,
            otherwise the contact map is silently misaligned """
        sequence = self.jacobian_sequence

        for engineer in [_MisplacedStripEngineer(), _ReorderingStripEngineer()]:
            with self.subTest(engineer=type(engineer).__name__):
                with self.assertRaises(ValueError) as raised:
                    engineer._compute_categorical_jacobian(sequence, batch_size=8)

                message = str(raised.exception)
                self.assertIn("residue 0", message)  # Only the first mismatch is actionable
                self.assertIn(str(engineer.aa_to_idx()[sequence[0]]), message)  # Token id expected there

    def test_categorical_jacobian_rejects_disagreeing_strip_special_tokens(self):
        """ A strip_special_tokens that disagrees with the tokenizer must fail loudly, not silently """
        engineer = _WrongStripEngineer()
        sequence = self.jacobian_sequence

        with self.assertRaises(ValueError) as raised:
            engineer._compute_categorical_jacobian(sequence, batch_size=8)

        # The counts are what makes the message actionable: it keeps one position too many
        message = str(raised.exception)
        self.assertIn(str(len(sequence) + 1), message)  # Positions this strip wrongly kept
        self.assertIn(str(len(sequence)), message)  # Residues actually in the sequence

    def test_categorical_jacobian_rejects_too_long_sequences(self):
        """ The Jacobian has no windowed variant, so an over-long sequence must be rejected, not truncated """
        engineer = _ShortContextEngineer()  # 10 residues + 2 special tokens > 8

        with self.assertRaises(SequenceTooLongError):
            engineer._compute_categorical_jacobian("MAGSMALMKQ", batch_size=8)

    def test_categorical_jacobian_allows_the_exact_context_length(self):
        """ The guard is exclusive, so a sequence that fills the context exactly must still be computed """
        engineer = _ShortContextEngineer()  # 6 residues + 2 special tokens == 8
        jac = engineer._compute_categorical_jacobian("MAGSMA", batch_size=8)
        self.assertEqual(tuple(jac.shape), (6, 20, 6, 20))

    @unittest.skipUnless(_ACCELERATOR, "Needs an accelerator: on CPU every tensor shares one device, so a "
                                       "self._device / input_ids.device mismatch cannot happen")
    def test_cpu_tokens_are_indexed_while_the_wrapper_holds_an_accelerator(self):
        """ A CustomBioEngineerModel's tokenize() may return CPU tensors - nothing in the ABC promises a
            device - while from_custom_model hands the wrapper get_device(). Every index tensor derived
            here therefore has to follow input_ids, not self._device.
        """
        engineer = _StandardEngineer(device=torch.device(_ACCELERATOR))
        sequence = self.jacobian_sequence

        input_ids, _ = engineer._tokenize([sequence])
        self.assertEqual(input_ids.device.type, "cpu", "The fixture must keep its tokens on the CPU")

        positions = engineer._residue_token_positions(input_ids, sequence)
        self.assertEqual(positions.tolist(), list(range(1, len(sequence) + 1)))  # +1 for BOS

        log_probs = engineer._get_masked_log_probabilities(sequence)
        self.assertEqual(tuple(log_probs.shape), (len(sequence), _VOCAB_SIZE))

        jac = engineer._compute_categorical_jacobian(sequence, batch_size=8)
        self.assertEqual(tuple(jac.shape), (len(sequence), 20, len(sequence), 20))

    def test_default_max_context_length(self):
        self.assertEqual(_NoBosEngineer().max_context_length(), MAX_CONTEXT_LENGTH)

    def test_random_baseline_rejects_too_long_sequences(self):
        baseline = BioEngineer.from_baseline(baseline=BioEngineerBaseline.RANDOM_BASELINE).model_wrapper
        sequence = "A" * (baseline.max_context_length() + 1)

        with self.assertRaises(SequenceTooLongError):
            baseline._compute_categorical_jacobian(sequence)


class CustomModelContextLengthTests(unittest.TestCase):
    """ The Jacobian guard asks the wrapper, so a custom model's declared context has to reach it """

    def test_context_length_defaults_and_overrides_reach_the_wrapper(self):
        self.assertEqual(_MinimalCustomModel().max_context_length(), MAX_CONTEXT_LENGTH)
        wrapper = CustomBioEngineerModelWrapper(custom_bioengineer=_LongContextCustomModel(),
                                                device=torch.device("cpu"))
        self.assertEqual(wrapper.max_context_length(), 2048)
