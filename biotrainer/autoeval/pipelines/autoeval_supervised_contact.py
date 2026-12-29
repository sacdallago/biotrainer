"""
This module contains the implementation of the AutoEval pipeline for supervised contact prediction.
Heavily inspired by: https://github.com/chandar-lab/AMPLIFY/blob/main/examples/contact_prediction.ipynb
"""

from __future__ import annotations

import torch
import numpy as np

from pathlib import Path
from dataclasses import dataclass
from sklearn.linear_model import LogisticRegression
from typing import Optional, List, Dict, Any, Tuple, Generator, Set

from biotrainer_core.input_files import load_contact_map, read_FASTA
from biotrainer_core.data_classes import SequenceData, ContactDatasetResult, ContactSingleProteinResult
from biotrainer_core.data_classes.autoeval import AutoEvalTask, AutoEvalProgress, ContactFrameworkReport, \
    DEV_MODE_INDICATOR, DEV_MODE_ABLATED_INDICATOR, AutoEvalDevMode

from .autoeval_pipeline_utils import get_dataset_result_from_single_contact_results

from ..core import AutoEvalFramework

from ...shared import get_device
from ...shared.metrics import evaluate_contact_dataset
from ...embedding.huggingface import HuggingfaceTransformerEmbedder
from ...embedding import get_embedding_service, CustomEmbedder, EmbedderInterface


@dataclass
class LogisticRegressionHyperParameters:
    solver: str = "lbfgs"
    l1_ratio: float = 0
    C: float = 1.0  # Permutated
    max_iter: int = 500
    seed: int = 0

    @staticmethod
    def all() -> List[LogisticRegressionHyperParameters]:
        hps = []
        for c in [0.01, 0.1, 1.0]:
            hps.append(LogisticRegressionHyperParameters(C=c))
        return hps


def _to_float32_numpy(arr) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().to(torch.float32).numpy()
    return np.asarray(arr, dtype=np.float32)


def _compute_global_rms(x: np.ndarray, chunk_size: int = 65536) -> float:
    if x.size == 0:
        return 1.0
    sum_sq = 0.0
    for start in range(0, x.shape[0], chunk_size):
        chunk = x[start:start + chunk_size].reshape(-1)
        sum_sq += float(np.einsum("i,i->", chunk, chunk, dtype=np.float64))
    rms = float(np.sqrt(sum_sq / x.size))
    if not np.isfinite(rms) or rms <= 0.0:
        return 1.0
    return rms


@dataclass
class _PerProteinData:
    seq_id: str
    sequence: str
    ground_truth_contact_map: np.ndarray
    attention_map: Optional[np.ndarray] = None
    dev_mode: bool = False


@dataclass
class _InputDataset:
    x_train: np.ndarray
    y_train: np.ndarray
    val_dataset: List[_PerProteinData]
    test_datasets: Dict[str, List[_PerProteinData]]  # [(seq_id, attention_map, ground_truth_contact_map)]


def _generate_flat_pairwise_dataset_input(seq_data: List[SequenceData], embedder: EmbedderInterface, contacts_dir_path):
    min_sep = 6  # https://github.com/chandar-lab/AMPLIFY/blob/main/examples/contact_prediction.ipynb

    x = []
    y = []
    for record in seq_data:
        seq_id = record.seq_id
        sequence = record.seq
        ground_truth_contact_map_path = contacts_dir_path / f"{seq_id}.npy"
        ground_truth_contact_map = load_contact_map(path=ground_truth_contact_map_path,
                                                    sequence=sequence,
                                                    structure_id=seq_id)

        pos = np.arange(ground_truth_contact_map.shape[0])
        diag_idx = np.expand_dims(pos, axis=0) - np.expand_dims(pos, axis=1) >= min_sep

        attention_map = embedder.compute_attention_map(sequence=sequence)

        x.append(_to_float32_numpy(attention_map[diag_idx, :].reshape(-1, attention_map.shape[-1])))
        y.append(np.asarray(ground_truth_contact_map[diag_idx].reshape(-1), dtype=np.float32))

    x = np.concatenate(x, axis=0) if x else np.empty((0, 0), dtype=np.float32)
    y = np.concatenate(y, axis=0) if y else np.empty((0,), dtype=np.float32)
    return x, y


def _generate_per_protein_dataset_input(seq_data: List[SequenceData],
                                        contacts_dir_path,
                                        embedder: Optional[EmbedderInterface] = None) -> List[_PerProteinData]:
    """ Generate per protein dataset input (val/test). If embedding_service is None (test),
        attention maps need to be computed lazily later """
    protein_inputs = []

    for record in seq_data:
        seq_id = record.seq_id
        sequence = record.seq
        ground_truth_contact_map_path = contacts_dir_path / f"{seq_id}.npy"
        ground_truth_contact_map = load_contact_map(path=ground_truth_contact_map_path,
                                                    sequence=sequence,
                                                    structure_id=seq_id)
        attention_map = None
        if embedder is not None:
            attention_map = embedder.compute_attention_map(sequence=sequence)

        per_protein_data = _PerProteinData(seq_id=seq_id,
                                           sequence=sequence,
                                           attention_map=attention_map,
                                           ground_truth_contact_map=ground_truth_contact_map,
                                           dev_mode=record.get_attribute("DEV_MODE") == "True",
                                           )
        protein_inputs.append(per_protein_data)

    return protein_inputs


def _load_data_and_generate_attention_maps(dataset_map: dict,
                                           embedder: EmbedderInterface,
                                           development_mode: bool) -> _InputDataset:
    # Train
    dataset_dir_path = dataset_map["train"]
    fasta_file_path = dataset_dir_path / "extracted_sequences.fasta"
    train_seqs = read_FASTA(fasta_file_path)

    contacts_dir_path = dataset_dir_path / "contacts"
    x_train, y_train = _generate_flat_pairwise_dataset_input(train_seqs, embedder, contacts_dir_path)

    # Val
    dataset_dir_path = dataset_map["val"]
    fasta_file_path = dataset_dir_path / "extracted_sequences.fasta"
    val_seqs = read_FASTA(fasta_file_path)

    contacts_dir_path = dataset_dir_path / "contacts"
    val_dataset = _generate_per_protein_dataset_input(val_seqs, contacts_dir_path, embedder=embedder)

    # Test
    test_datasets = {}
    for test_path in dataset_map["test"]:
        test_name = test_path.stem
        test_fasta_file_path = test_path / "extracted_sequences.fasta"
        test_seqs = read_FASTA(test_fasta_file_path)
        if development_mode:
            subsampled_test_seqs = [test_seq for test_seq in test_seqs if test_seq.get_attribute("DEV_MODE") == "True"]
            assert len(subsampled_test_seqs) > 0, "No sequences found in development mode!"
            assert len(subsampled_test_seqs) < len(test_seqs), "All sequences are in development mode!"
            test_seqs = subsampled_test_seqs

        contacts_dir_path = test_path / "contacts"
        # Lazy compute attention maps later
        test_datasets[test_name] = _generate_per_protein_dataset_input(test_seqs, contacts_dir_path,
                                                                       embedder=None)

    return _InputDataset(x_train=x_train, y_train=y_train, val_dataset=val_dataset, test_datasets=test_datasets)


def _fit_logistic_regression(
        x_train: np.ndarray,
        y_train: np.ndarray,
        hp: LogisticRegressionHyperParameters,
        *,
        rms: Optional[float] = None,
        already_scaled: bool = False,
) -> LogisticRegression:
    if rms is None:
        rms = 1.0 if already_scaled else _compute_global_rms(x_train)

    need_scale = (not already_scaled) and (rms != 1.0)
    scale_in_place = need_scale and x_train.flags.writeable and np.issubdtype(x_train.dtype, np.floating)
    x_fit = x_train
    scale = None
    if need_scale:
        if scale_in_place:
            scale = np.asarray(rms, dtype=x_train.dtype)
            x_train /= scale
        else:
            dtype = x_train.dtype if np.issubdtype(x_train.dtype, np.floating) else np.float32
            x_fit = x_train / np.asarray(rms, dtype=dtype)

    try:
        clf = LogisticRegression(
            solver=hp.solver,
            l1_ratio=hp.l1_ratio,
            C=hp.C,
            max_iter=hp.max_iter,
            random_state=hp.seed,
        )
        clf.fit(x_fit, y_train)
    finally:
        if scale_in_place:
            x_train *= scale

    if rms != 1.0:
        clf.coef_ = clf.coef_ / np.asarray(rms, dtype=clf.coef_.dtype)
    return clf


def _train_logistic_regression(current_task_name: str, input_dataset: _InputDataset) -> LogisticRegression:
    x_train = input_dataset.x_train
    y_train = input_dataset.y_train
    val_dataset = input_dataset.val_dataset

    hyper_params = LogisticRegressionHyperParameters.all()
    rms = _compute_global_rms(x_train)
    scale_in_place = rms != 1.0 and x_train.flags.writeable and np.issubdtype(x_train.dtype, np.floating)
    x_scaled = x_train
    scale = None
    if rms != 1.0:
        if scale_in_place:
            scale = np.asarray(rms, dtype=x_train.dtype)
            x_train /= scale
        else:
            dtype = x_train.dtype if np.issubdtype(x_train.dtype, np.floating) else np.float32
            x_scaled = x_train / np.asarray(rms, dtype=dtype)

    best_clf = None
    best_long_p_at_l_val = -np.inf
    try:
        for idx, hp in enumerate(hyper_params):
            idx = idx + 1  # One-indexed for easier log reading
            print(f"{current_task_name}: Training classifier {idx} (Total: {len(hyper_params)})")
            clf = _fit_logistic_regression(x_scaled, y_train, hp, rms=rms, already_scaled=True)

            # Test on Val dataset
            _, val_dataset_result = _test_logistic_regression(clf=clf, test_set_name=f"Val-Clf{idx}",
                                                              per_protein_data=val_dataset,
                                                              )
            long_p_at_l2_val = val_dataset_result.long_PatL2()
            print(f"{current_task_name}: long_P@L2 for hyperparameters {hp}: {long_p_at_l2_val}")
            if long_p_at_l2_val is None:
                raise ValueError(f"long_P@L2 not found in Val dataset result for hyperparameters: {hp}")
            if long_p_at_l2_val > best_long_p_at_l_val:
                best_clf = clf
                best_long_p_at_l_val = long_p_at_l2_val
    finally:
        if scale_in_place:
            x_train *= scale

    print(f"{current_task_name}: After {len(hyper_params)} hyper param combinations, "
          f"found best long_P@L2: {best_long_p_at_l_val} for linear classifier!")
    assert best_clf is not None, "Best classifier not found!"
    return best_clf


def _test_logistic_regression(clf: LogisticRegression, test_set_name: str,
                              per_protein_data: List[_PerProteinData],
                              embedder: Optional[EmbedderInterface] = None) -> Tuple[
    Dict[str, ContactSingleProteinResult], ContactDatasetResult]:
    def predict_function(data_point: _PerProteinData):
        if data_point.attention_map is not None:
            attention_map = data_point.attention_map
        else:
            assert embedder is not None, "Attention map not provided, but embedding service is None!"
            attention_map = embedder.compute_attention_map(sequence=data_point.sequence)

        attention_map = _to_float32_numpy(attention_map)
        return (clf.predict_proba(attention_map.reshape(-1, attention_map.shape[-1]))[:, 1]
                .reshape(data_point.ground_truth_contact_map.shape))

    def evaluate() -> Generator[ContactSingleProteinResult, None, None]:
        yield from evaluate_contact_dataset(dataset_name=test_set_name,
                                            items=per_protein_data,
                                            predict_func=predict_function,
                                            get_ground_truth_func=lambda d: d.ground_truth_contact_map,
                                            get_seq_id_func=lambda d: d.seq_id
                                            )

    single_results = {}
    for single_result in evaluate():
        single_results[single_result.protein_name] = single_result

    dataset_result = get_dataset_result_from_single_contact_results(
        dataset_name=test_set_name,
        single_results=list(single_results.values()),
    )

    return single_results, dataset_result


def autoeval_supervised_contact_pipeline(framework: AutoEvalFramework,
                                         embedder_name: str,
                                         output_dir: Path,
                                         autoeval_tasks: List[Tuple[AutoEvalTask, Dict[str, Any]]],
                                         development_mode: bool,
                                         framework_report: ContactFrameworkReport,
                                         custom_embedder: Optional[CustomEmbedder] = None,
                                         device=None):
    embedder = custom_embedder
    if not embedder:  # Load via embedder_name
        embedding_service = get_embedding_service(embedder_name=embedder_name, device=get_device(device),
                                                  custom_tokenizer_config=None)
        if not isinstance(embedding_service._embedder, HuggingfaceTransformerEmbedder):
            raise ValueError(f"Only HuggingfaceTransformers are supported for supervised contact tasks, "
                             f"but got {embedding_service._embedder}!")
        embedder = embedding_service._embedder

    autoeval_tasks = [task for task, _ in autoeval_tasks]  # Ignore config for supervised contact
    assert len(autoeval_tasks) == 1, "Only one supervised contact task is supported!"
    total_tasks = 1
    task = autoeval_tasks[0]
    current_task_name = task.combined_name() + (DEV_MODE_INDICATOR if development_mode else "")
    print(f"The following tasks will be executed in order: {current_task_name} (total {total_tasks})")

    print(f"Running task {current_task_name}...")
    yield AutoEvalProgress(completed_tasks=0,
                           total_tasks=total_tasks,
                           current_task_name=current_task_name,
                           current_framework_name=framework.get_name())

    # (1) Set up dataset map from input files
    print(f"{current_task_name}: Loading data..")
    dataset_map = {"train": None,
                   "val": None,
                   "test": []
                   }
    input_dirs = task.input_files
    for input_dir in input_dirs:
        dir_name = input_dir.name
        if dir_name in dataset_map:
            dataset_map[dir_name] = input_dir
        else:
            dataset_map["test"].append(input_dir)

    assert dataset_map["train"] is not None, f"Missing train dataset for task: {current_task_name}"
    assert dataset_map["val"] is not None, f"Missing val dataset for task: {current_task_name}"
    assert len(dataset_map["test"] or []) > 0, f"Missing test datasets for task: {current_task_name}"

    # (2) Data Collection
    input_dataset = _load_data_and_generate_attention_maps(dataset_map=dataset_map,
                                                           embedder=embedder,
                                                           development_mode=development_mode)

    # (3) Training
    print(f"{current_task_name}: Training classifiers..")
    best_clf = _train_logistic_regression(current_task_name=current_task_name, input_dataset=input_dataset)

    # (4) Test
    test_datasets = input_dataset.test_datasets
    for test_set_name, test_data in test_datasets.items():
        per_protein_results, dataset_result = _test_logistic_regression(clf=best_clf,
                                                                        test_set_name=test_set_name,
                                                                        per_protein_data=test_data,
                                                                        embedder=embedder,
                                                                        )
        final_test_set_name = test_set_name + DEV_MODE_INDICATOR if development_mode else test_set_name
        framework_report.update_result(task_name=final_test_set_name,
                                       per_protein_results=per_protein_results,
                                       dataset_result=dataset_result,
                                       )

        # Calculate ablated metrics without dev mode sequences after full evaluation
        if not development_mode and framework.get_dev_mode() == AutoEvalDevMode.DEV_DATASET_TEST:
            dev_seq_ids = {p.seq_id for p in test_data if p.dev_mode}
            ablated_single_results = [res for seq_id, res in per_protein_results.items()
                                      if seq_id not in dev_seq_ids]
            if 0 < len(ablated_single_results) < len(per_protein_results):
                ablated_task_name = test_set_name + DEV_MODE_ABLATED_INDICATOR
                ablated_dataset_result = get_dataset_result_from_single_contact_results(
                    dataset_name=ablated_task_name,
                    single_results=ablated_single_results,
                )
                framework_report.update_result(
                    task_name=ablated_task_name,
                    per_protein_results={res.protein_name: res for res in ablated_single_results},
                    dataset_result=ablated_dataset_result,
                )
                print(f"Added ablated task result for {ablated_task_name} ({len(ablated_single_results)} proteins)")
    print(f"Finished task {current_task_name}!")

    print(f"Autoeval supervised contact pipeline on framework {framework.get_name()} "
          f"for {embedder_name} finished successfully!")
    yield AutoEvalProgress(completed_tasks=total_tasks, total_tasks=total_tasks,
                           current_task_name=current_task_name,
                           current_framework_name=framework.get_name(),
                           final_report=framework_report)
