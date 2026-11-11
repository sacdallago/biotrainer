from __future__ import annotations

import torch

from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from biotrainer_core.data_classes import ZeroShotMethod
from typing import Optional, Callable, Tuple, List, Union, Generator, Dict, Any
from biotrainer_core.data_classes.autoeval import (
    AutoEvalProgress, AutoEvalReport, FrameworkReport, AutoEvalTask,
    AutoEvalMode, SupervisedFrameworkReport, UnsupervisedFrameworkReport,
    ZeroShotFrameworkReport, ContactFrameworkReport
)

from .core import AutoEvalFramework, clear_autoeval_cache
from .pipelines import (setup_output_dir, validate_input, autoeval_supervised_pipeline,
                        autoeval_zeroshot_pipeline, autoeval_zeroshot_contact_pipeline,
                        autoeval_unsupervised_pipeline,
                        autoeval_supervised_contact_pipeline, get_unique_framework_sequences,
                        check_h5_file, setup_embedder)
from .autoeval_frameworks import AvailableFramework

from ..shared import get_device
from ..bioengineer import BioEngineer
from ..bioengineer.bioengineer_utils import JACOBIAN_PRECISIONS
from ..embedding import CustomEmbedder, EmbeddingService
from ..training.output_files import BiotrainerOutputObserver


@dataclass
class _AutoEvalTaskRunnerParams:
    task_config_tuples: List[Tuple[AutoEvalTask, Dict[str, Any]]]
    embeddings_file_per_residue: Optional[Path]
    embeddings_file_per_sequence: Optional[Path]
    device: Optional[Any]


@dataclass
class _AutoEvalTaskRunner:
    framework: AutoEvalFramework
    runner: Callable[[_AutoEvalTaskRunnerParams], Generator[AutoEvalProgress, None, None]]

class AutoEval:
    def __init__(self,
                 embedder_name: str,
                 output_dir: Union[Path, str] = "autoeval_output",
                 force_download: bool = False,
                 use_half_precision: bool = False,
                 min_seq_length: int = 0,
                 max_seq_length: int = 2000,
                 custom_storage_path: Optional[Union[Path, str]] = None,
                 precomputed_per_residue_embeddings: Optional[Path] = None,
                 precomputed_per_sequence_embeddings: Optional[Path] = None,
                 custom_embedder: Optional[CustomEmbedder] = None,
                 custom_bioengineer: Optional[BioEngineer] = None,
                 development_mode: bool = True,
                 ):
        """
        Initialize the AutoEval class for evaluating embedders across multiple frameworks.

        :param embedder_name: The name of the embedder. Usually a HuggingFace pretrained embedder 
            in format 'org/embed_name'.
        :param output_dir: The directory to save the output to. Defaults to "autoeval_output".
        :param force_download: Flag to determine whether to force re-downloading the framework datasets. 
            Defaults to False. Cannot be used together with custom_storage_path.
        :param use_half_precision: Flag to determine whether to use half-precision floating point 
            (float16) for the embedder. Defaults to False.
        :param min_seq_length: The minimum sequence length to pre-filter the framework datasets. 
            Defaults to 0.
        :param max_seq_length: The maximum sequence length to pre-filter the framework datasets. 
            Defaults to 2000.
        :param custom_storage_path: Optional path where to store the framework datasets if not 
            downloaded yet. Cannot be used together with force_download.
        :param precomputed_per_residue_embeddings: Optional path to precomputed per-residue embeddings.
            Must be provided together with precomputed_per_sequence_embeddings.
            The embeddings must be stored by sequence hash in a .h5 file. 
            Learn more here: docs/h5_file_standardization.md
        :param precomputed_per_sequence_embeddings: Optional path to precomputed per-sequence embeddings.
            Must be provided together with precomputed_per_residue_embeddings.
            The embeddings must be stored by sequence hash in a .h5 file. 
            Learn more here: docs/h5_file_standardization.md
        :param custom_embedder: Optional custom embedder instance that provides custom embedding functions.
            If provided, it is used instead of the biotrainer embedding service.
            Cannot be used together with precomputed embeddings.
        :param development_mode: If True, only subsets of the data are used for evaluation. Useful for fast development,
            and to have a separate evaluation run on the full dataset.
        :param custom_bioengineer: Optional custom bioengineer instance to use for zero-shot evaluation.
        :raises ValueError: If force_download and custom_storage_path are both provided.
        :raises ValueError: If only one of the precomputed embedding paths is provided.
        :raises ValueError: If both precomputed embeddings and custom_embedder are provided.
        """
        if force_download and custom_storage_path:
            raise ValueError(f"Cannot force download and use custom storage path at the same time!"
                             f"force_download only clears the cache directory, "
                             f"so it is not necessary when using custom_storage_path, "
                             f"just make sure that that is up-to-date.")
        if (precomputed_per_residue_embeddings is None) ^ (precomputed_per_sequence_embeddings is None):
            raise ValueError(
                f"You must provide either paths to both precomputed per-sequence and per-residue embeddings "
                f"or no precomputed path at all!")
        using_precomputed_embeddings = precomputed_per_residue_embeddings is not None and precomputed_per_sequence_embeddings is not None

        using_custom_embedding_functions = custom_embedder is not None

        if using_precomputed_embeddings and using_custom_embedding_functions:
            raise ValueError(f"You must either provide precomputed embeddings or custom embedding functions, not both!")

        self.output_dir = Path(output_dir)
        self.embedder_name = embedder_name
        self.force_download = force_download
        self.min_seq_length = min_seq_length
        self.max_seq_length = max_seq_length
        self.use_half_precision = use_half_precision
        self.custom_storage_path = custom_storage_path
        self.development_mode = development_mode

        # Embeddings
        self.precomputed_per_residue_embeddings = precomputed_per_residue_embeddings
        self.precomputed_per_sequence_embeddings = precomputed_per_sequence_embeddings
        self.custom_embedder = custom_embedder

        # Bioengineer
        self.bioengineer = custom_bioengineer

        # Results
        self.autoeval_report: Optional[AutoEvalReport] = None
        self._frameworks_to_runners: Dict[AutoEvalFramework, Optional[_AutoEvalTaskRunner]] = {}
        self._framework_task_filters: Dict[AutoEvalFramework, Optional[Callable[[AutoEvalTask], bool]]] = {}
        self._results: Dict[AutoEvalFramework, FrameworkReport] = {}

    @classmethod
    def recommended_development_pipeline(cls,
                                         embedder_name: str,
                                         output_dir: Union[Path, str] = "autoeval_output",
                                         force_download: bool = False,
                                         use_half_precision: bool = False,
                                         custom_storage_path: Optional[Union[Path, str]] = None,
                                         precomputed_per_residue_embeddings: Optional[Path] = None,
                                         precomputed_per_sequence_embeddings: Optional[Path] = None,
                                         custom_embedder: Optional[CustomEmbedder] = None,
                                         custom_bioengineer: Optional[BioEngineer] = None,
                                         ):
        """
        Use the recommended development pipeline for AutoEval.

        Uses PBC_Supervised for supervised structure and function task prediction.
        Uses PGYM for zeroshot variant effect prediction.
        Uses PBC_Supervised_contact for supervised contact prediction (faster and similarly accurate as zeroshot contact prediction).

        For docs of the parameters, see the AutoEval() constructor.
        """
        return (AutoEval(embedder_name=embedder_name,
                         output_dir=output_dir,
                         force_download=force_download,
                         use_half_precision=use_half_precision,
                         min_seq_length=0,
                         max_seq_length=2000,
                         custom_storage_path=custom_storage_path,
                         precomputed_per_residue_embeddings=precomputed_per_residue_embeddings,
                         precomputed_per_sequence_embeddings=precomputed_per_sequence_embeddings,
                         custom_embedder=custom_embedder,
                         custom_bioengineer=custom_bioengineer,
                         development_mode=True).
                pbc_supervised().
                pgym(zero_shot_method=ZeroShotMethod.MASKED_MARGINALS).
                pbc_supervised_contact())

    def _setup_runner_params(self, devices: Optional[List[Union[str, torch.device]]] = None) -> Dict[
        AutoEvalFramework, _AutoEvalTaskRunnerParams]:
        # Clear cache if requested
        if self.force_download:
            clear_autoeval_cache()

        all_to_embed_per_res = {}
        all_to_embed_per_seq = {}
        framework_to_tuples = {}
        for framework_obj in self._frameworks_to_runners.keys():
            task_config_tuples, to_embed_per_res, to_embed_per_seq = get_unique_framework_sequences(
                framework=framework_obj,
                min_seq_length=self.min_seq_length,
                max_seq_length=self.max_seq_length,
                custom_storage_path=self.custom_storage_path,
                task_filter=self._framework_task_filters.get(framework_obj),
                development_mode=self.development_mode)
            framework_to_tuples[framework_obj] = task_config_tuples
            all_to_embed_per_res.update(to_embed_per_res)
            all_to_embed_per_seq.update(to_embed_per_seq)

        embeddings_file_per_residue = None
        embeddings_file_per_sequence = None
        if len(all_to_embed_per_res) > 0 or len(all_to_embed_per_seq) > 0:
            embeddings_file_per_residue, embeddings_file_per_sequence = self._pre_embed(all_to_embed_per_res,
                                                                                        all_to_embed_per_seq,
                                                                                        devices=devices)

        framework_to_params = {}
        for i, (framework_obj, task_config_tuples) in enumerate(framework_to_tuples.items()):
            device = get_device(devices[i % len(devices)]) if devices else None
            runner_params = _AutoEvalTaskRunnerParams(task_config_tuples=task_config_tuples,
                                                      embeddings_file_per_residue=embeddings_file_per_residue,
                                                      embeddings_file_per_sequence=embeddings_file_per_sequence,
                                                      device=device)
            framework_to_params[framework_obj] = runner_params

        return framework_to_params

    def _pre_embed(self, all_unique_per_residue, all_unique_per_sequence,
                   devices: Optional[List[Union[str, torch.device]]] = None):
        embedder = setup_embedder(embedder_name=self.embedder_name,
                                  output_dir=self.output_dir,
                                  precomputed_per_residue_embeddings=self.precomputed_per_residue_embeddings,
                                  precomputed_per_sequence_embeddings=self.precomputed_per_sequence_embeddings,
                                  custom_embedder=self.custom_embedder,
                                  device=devices[0] if devices else None
                                  )
        # Embed per-residue
        embeddings_file_per_residue = None
        n_per_res = len(all_unique_per_residue)
        if n_per_res > 0:  # Can be zero sometimes (task filter, unsupervised)
            print(f"Embedding {n_per_res} sequences per_residue")
            embeddings_file_per_residue = embedder.per_residue_path(
                [seq_record.seq for _, seq_record in all_unique_per_residue.items()]
            )
            check_h5_file(name="per-residue",
                          h5_path=embeddings_file_per_residue,
                          expected_length=n_per_res)

        # Embed per-sequence
        embeddings_file_per_sequence = None
        n_per_seq = len(all_unique_per_sequence)
        if n_per_seq > 0:
            print(f"Embedding {n_per_seq} sequences per_sequence")
            embeddings_file_per_sequence = embedder.per_sequence_path(
                [seq_record.seq for _, seq_record in all_unique_per_sequence.items()]
            )
            check_h5_file(name="per-sequence", h5_path=embeddings_file_per_sequence,
                      expected_length=n_per_seq)

        if n_per_res > 0 or n_per_seq > 0:
            print("Calculated embeddings successfully!")
        else:
            assert False, f"Nothing to embed - so _pre_embed should not have been called!"

        return embeddings_file_per_residue, embeddings_file_per_sequence

    def _create_empty_framework_report(self, framework_obj: AutoEvalFramework,
                                       zero_shot_method: Optional[ZeroShotMethod] = None) -> FrameworkReport:
        match framework_obj.get_mode():
            case AutoEvalMode.SUPERVISED:
                return SupervisedFrameworkReport.empty(min_seq_len=self.min_seq_length, max_seq_len=self.max_seq_length)
            case AutoEvalMode.UNSUPERVISED:
                return UnsupervisedFrameworkReport.empty(min_seq_len=self.min_seq_length, max_seq_len=self.max_seq_length)
            case AutoEvalMode.ZERO_SHOT:
                assert zero_shot_method is not None, "zero_shot_method must be provided for zero-shot framework!"
                return ZeroShotFrameworkReport.empty(method=zero_shot_method)
            case AutoEvalMode.ZERO_SHOT_CONTACT:
                assert zero_shot_method is not None, "zero_shot_method must be provided for zero-shot contact framework!"
                return ContactFrameworkReport.empty(method=zero_shot_method)
            case AutoEvalMode.SUPERVISED_CONTACT_ATTENTION:
                return ContactFrameworkReport.empty()
            case _:
                raise ValueError(f"Unknown framework mode: {framework_obj.get_mode()}")

    def _general_task_setup(self, available_framework: AvailableFramework,
                            zero_shot_method: Optional[ZeroShotMethod] = None) -> Tuple[AutoEvalFramework, bool, Path, FrameworkReport]:
        framework_obj: AutoEvalFramework = validate_input(available_framework,
                                                          zero_shot_method=zero_shot_method,
                                                          min_seq_length=self.min_seq_length,
                                                          max_seq_length=self.max_seq_length)

        if framework_obj in self._frameworks_to_runners.keys():
            raise ValueError(f"Framework {framework_obj.get_name()} already added to AutoEval!")

        # Setup
        output_dir = setup_output_dir(base_dir=self.output_dir,
                                      embedder_name=self.embedder_name,
                                      framework_name=framework_obj.get_name())
        # Check if results already exist
        if not self.autoeval_report:
            self.autoeval_report = AutoEvalReport.loaded_or_empty(embedder_name=self.embedder_name,
                                                                  training_date=str(datetime.now().date().isoformat()),
                                                                  output_dir=self.output_dir)
        # Framework results already exist -> skip execution
        assert self.autoeval_report is not None
        maybe_framework_result = self.autoeval_report.maybe_framework_result(framework_name=framework_obj.get_name())
        skip_execution = False
        if maybe_framework_result:
            if maybe_framework_result.task_filter_applied:
                # A filtered report only covers a subset of the framework, so it can never stand in for this run.
                # Predicates cannot be compared, so even an identical subset is run again rather than reused.
                print(f"Autoeval report for framework {available_framework} exists, but only for a subset of "
                      f"tasks. Running now!")
            else:
                dev_mode = maybe_framework_result.used_development_mode()
                full_evaluation_exists = not dev_mode  # Full evaluation always contains development mode so can be skipped
                full_evaluation_desired = not self.development_mode
                if full_evaluation_exists:
                    print(f"Autoeval report for framework {available_framework} already exists, "
                          f"execution will be skipped!")
                    self._results[framework_obj] = maybe_framework_result
                    skip_execution = True
                elif full_evaluation_desired:
                    print(f"Autoeval report for framework exists, but only in development mode. "
                          f"Running full evaluation now!")
                else:  # Dev mode requested and exists
                    print(
                        f"Autoeval development report for framework {available_framework} already exists, "
                        f"execution will be skipped!")
                    self._results[framework_obj] = maybe_framework_result
                    skip_execution = True

        framework_report = maybe_framework_result if maybe_framework_result is not None else self._create_empty_framework_report(
            framework_obj=framework_obj, zero_shot_method=zero_shot_method)

        return framework_obj, skip_execution, output_dir, framework_report

    def _supervised_task(self,
                         available_framework: AvailableFramework,
                         custom_output_observers: Optional[List[BiotrainerOutputObserver]] = None,
                         task_filter: Optional[Callable[[AutoEvalTask], bool]] = None, ):
        framework_obj, skip_execution, output_dir, framework_report = self._general_task_setup(available_framework)
        if skip_execution:
            return self
        self._framework_task_filters[framework_obj] = task_filter

        def runner_function(runner_params: _AutoEvalTaskRunnerParams):
            # Supervised tasks ignore the development_mode, because it can simply be switched on/off in the dashboard
            # (Looking at validation vs. test set performance)
            return autoeval_supervised_pipeline(
                embedder_name=self.embedder_name,
                framework=framework_obj,
                embeddings_file_per_residue=runner_params.embeddings_file_per_residue,
                embeddings_file_per_sequence=runner_params.embeddings_file_per_sequence,
                output_dir=output_dir,
                task_config_tuples=runner_params.task_config_tuples,
                framework_report=framework_report,
                custom_output_observers=custom_output_observers,
                device=runner_params.device)

        self._frameworks_to_runners[framework_obj] = _AutoEvalTaskRunner(framework=framework_obj,
                                                                         runner=runner_function)
        return self

    def pbc_supervised(self,
                       custom_output_observers: Optional[List[BiotrainerOutputObserver]] = None,
                       task_filter: Optional[Callable[[AutoEvalTask], bool]] = None,
                       ) -> AutoEval:
        """
        Add PBC supervised evaluation tasks to the AutoEval pipeline.

        :param custom_output_observers: Optional list of custom training output observers
            for monitoring and logging training progress.
        :param task_filter: Optional predicate restricting the run to the tasks it selects, e.g.
            ``lambda task: task.dataset_name == "scl"``. Only the selected tasks are embedded and evaluated.
            Raises ValueError if it selects no task. One task per dataset and split.
        :return: The AutoEval instance for method chaining.
        """
        return self._supervised_task(AvailableFramework.PBC_SUPERVISED, custom_output_observers, task_filter)

    def flip(self,
             custom_output_observers: List[BiotrainerOutputObserver] = None,
             task_filter: Optional[Callable[[AutoEvalTask], bool]] = None,
             ) -> AutoEval:
        """
        Add FLIP supervised evaluation tasks to the AutoEval pipeline.

        :param custom_output_observers: Optional list of custom training output observers
            for monitoring and logging training progress.
        :param task_filter: Optional predicate restricting the run to the tasks it selects, e.g.
            ``lambda task: task.dataset_name == "meltome"``. Only the selected tasks are embedded and
            evaluated. Raises ValueError if it selects no task. One task per dataset and split.
        :return: The AutoEval instance for method chaining.
        """
        return self._supervised_task(AvailableFramework.FLIP, custom_output_observers, task_filter)

    def pbc_unsupervised(self, task_filter: Optional[Callable[[AutoEvalTask], bool]] = None):
        """
        Add PBC Unsupervised evaluation tasks to the AutoEval pipeline.

        Uses embedding-based annotation transfer (EAT) to evaluate model embeddings. Does not allow development
        mode at the moment (raises ValueError).

        :param task_filter: Optional predicate restricting the run to the tasks it selects. Raises ValueError
            if it selects no task. PGYM has only three tasks - "virus", "nonvirus" and "total" - each holding
            many DMS assays, so individual assays cannot be selected this way.
        :return: The AutoEval instance for method chaining.
        """
        #if self.development_mode:
        #    raise ValueError("Development mode is not allowed for PBC Unsupervised evaluation at the moment."
        #                     "It can be forced to run via removing this check.")

        framework_obj, skip_execution, output_dir, framework_report = self._general_task_setup(
            AvailableFramework.PBC_UNSUPERVISED,
        )
        if skip_execution:
            return self
        self._framework_task_filters[framework_obj] = task_filter

        def runner_function(runner_params: _AutoEvalTaskRunnerParams):
            return autoeval_unsupervised_pipeline(embedder_name=self.embedder_name,
                                                  framework=framework_obj,
                                                  embeddings_file_per_sequence=runner_params.embeddings_file_per_sequence,
                                                  task_config_tuples=runner_params.task_config_tuples,
                                                  output_dir=output_dir,
                                                  framework_report=framework_report,
                                                  development_mode=self.development_mode,
                                                  device=runner_params.device)

        self._frameworks_to_runners[framework_obj] = _AutoEvalTaskRunner(framework=framework_obj,
                                                                         runner=runner_function
                                                                         )
        return self

    def pgym(self, zero_shot_method: ZeroShotMethod,
             task_filter: Optional[Callable[[AutoEvalTask], bool]] = None):
        """
        Add PGYM zero-shot evaluation tasks to the AutoEval pipeline.

        :param zero_shot_method: The zero-shot method to use for evaluation
            (e.g., ZeroShotMethod.WT_MARGINALS, ZeroShotMethod.MASKED_MARGINALS).
        :param task_filter: Optional predicate restricting the run to the tasks it selects. Raises ValueError
            if it selects no task. PGYM has only three tasks - "virus", "nonvirus" and "total" - each holding
            many DMS assays, so individual assays cannot be selected this way.
        :return: The AutoEval instance for method chaining.
        """
        framework_obj, skip_execution, output_dir, framework_report = self._general_task_setup(AvailableFramework.PGYM,
                                                                                     zero_shot_method=zero_shot_method)
        if skip_execution:
            return self
        self._framework_task_filters[framework_obj] = task_filter

        def runner_function(runner_params: _AutoEvalTaskRunnerParams):
            bioengineer = self.bioengineer
            if not bioengineer:
                bioengineer = BioEngineer.from_name(name=self.embedder_name, device=runner_params.device)
            return autoeval_zeroshot_pipeline(
                framework=framework_obj,
                embedder_name=self.embedder_name,
                autoeval_tasks=runner_params.task_config_tuples,
                zero_shot_method=zero_shot_method,
                output_dir=output_dir,
                framework_report=framework_report,
                bioengineer=bioengineer,
                development_mode=self.development_mode,
                device=runner_params.device,
            )

        self._frameworks_to_runners[framework_obj] = _AutoEvalTaskRunner(framework=framework_obj,
                                                                         runner=runner_function
                                                                         )
        return self

    def pbc_zeroshot_contact(self, zero_shot_method: ZeroShotMethod = ZeroShotMethod.JACOBIAN_CONTACT,
                             task_filter: Optional[Callable[[AutoEvalTask], bool]] = None,
                             batch_size: int = 32,
                             jacobian_precision: str = "auto",
                             ):
        """
        Add PBC zero-shot contact prediction evaluation tasks to the AutoEval pipeline.

        :param zero_shot_method: The zero-shot method to use for contact prediction.
            Defaults to ZeroShotMethod.JACOBIAN_CONTACT.
        :param task_filter: Optional predicate restricting the run to the tasks it selects, e.g.
            ``lambda task: task.dataset_name == "casp14"``. Raises ValueError if it selects no task.
            One task per contact dataset.
        :param batch_size: Batch size to be used when computing the categorical Jacobian.
        :param jacobian_precision: Precision of the categorical Jacobian's forward passes on CUDA: "auto", "fp16",
            "bf16" or "fp32". fp16 and bf16 fall back to fp32 if the Jacobian is not finite, "auto" is fp16 until
            that happens once. Always fp32 on other devices.
        :return: The AutoEval instance for method chaining.
        """
        if jacobian_precision not in JACOBIAN_PRECISIONS:
            raise ValueError(f"Jacobian precision {jacobian_precision} not supported, "
                             f"must be one of {JACOBIAN_PRECISIONS}!")
        framework_obj, skip_execution, output_dir, framework_report = self._general_task_setup(
            AvailableFramework.PBC_ZEROSHOT_CONTACT,
            zero_shot_method=zero_shot_method)
        if skip_execution:
            return self
        self._framework_task_filters[framework_obj] = task_filter

        def runner_function(runner_params: _AutoEvalTaskRunnerParams):
            bioengineer = self.bioengineer
            if not bioengineer:
                bioengineer = BioEngineer.from_name(name=self.embedder_name, device=runner_params.device)
            return autoeval_zeroshot_contact_pipeline(
                framework=framework_obj,
                embedder_name=self.embedder_name,
                zero_shot_method=zero_shot_method,
                autoeval_tasks=runner_params.task_config_tuples,
                output_dir=output_dir,
                framework_report=framework_report,
                bioengineer=bioengineer,
                device=runner_params.device,
                development_mode=self.development_mode,
                batch_size=batch_size,
                jacobian_precision=jacobian_precision,
            )

        self._frameworks_to_runners[framework_obj] = _AutoEvalTaskRunner(framework=framework_obj,
                                                                         runner=runner_function
                                                                         )

        return self

    def pbc_supervised_contact(self, task_filter: Optional[Callable[[AutoEvalTask], bool]] = None):
        """
        Add PBC supervised contact prediction evaluation tasks to the AutoEval pipeline.

        :param task_filter: Optional predicate restricting the run to the tasks it selects. Raises ValueError
            if it selects no task. This framework currently builds a single task holding every dataset, so
            filtering can only keep or reject the whole framework.
        :return: The AutoEval instance for method chaining.
        """
        framework_obj, skip_execution, output_dir, framework_report = self._general_task_setup(
            AvailableFramework.PBC_SUPERVISED_CONTACT)
        if skip_execution:
            return self
        self._framework_task_filters[framework_obj] = task_filter
        self._frameworks_to_runners[framework_obj] = _AutoEvalTaskRunner(framework=framework_obj, runner=
        lambda task_params: autoeval_supervised_contact_pipeline(
            framework=framework_obj,
            embedder_name=self.embedder_name,
            autoeval_tasks=task_params.task_config_tuples,
            output_dir=output_dir,
            framework_report=framework_report,
            device=task_params.device,
            custom_embedder=self.custom_embedder,
            development_mode=self.development_mode)
                                                                         )
        return self

    def run(self, device: Optional[Union[str, torch.device]] = None) -> AutoEvalReport:
        """
        Execute all configured evaluation tasks sequentially.

        :param device: Optional device specifier for embedding/model computations 
            (e.g., 'cuda:0', 'cuda:1', 'cpu'). If not specified, the default device is used.
        :return: An AutoEvalReport containing the evaluation results for all frameworks.
        :raises RuntimeError: If no progress or final report is returned from a task.
        :raises AssertionError: If the autoeval report is None before task execution.
        """
        print("*** Running autoeval pipeline... ***")
        framework_to_params = self._setup_runner_params(devices=[device] if device else None)

        # Make sure that autoeval report exists and all existing results are added and synced to disk
        assert self.autoeval_report is not None, f"Autoeval report is None before task execution!"
        for framework, existing_results in self._results.items():
            self.autoeval_report.add_framework_report(framework_name=framework.get_name(),
                                                      framework_mode=framework.get_mode(),
                                                      report=existing_results)
        self.autoeval_report.write(self.output_dir)

        # Execute tasks
        for framework, params in framework_to_params.items():
            task_runner = self._frameworks_to_runners[framework]
            assert task_runner is not None, f"Runner for framework {framework.get_name()} is None!"
            current_progress = None
            for progress in task_runner.runner(params):
                print(progress.pipeline_progress_info())
                current_progress = progress
            if current_progress is None:
                raise RuntimeError("No progress was returned from autoeval task!")
            final_report = current_progress.final_report
            if final_report is None:
                raise RuntimeError("No final report was returned from autoeval task!")
            # Mark subset runs, so that a later unfiltered run does not mistake this report for a complete one
            final_report.task_filter_applied = self._framework_task_filters.get(framework) is not None
            self.autoeval_report.add_framework_report(framework_name=framework.get_name(),
                                                      framework_mode=framework.get_mode(),
                                                      report=final_report)
            self.autoeval_report.write(self.output_dir)

        print("*** Finished autoeval pipeline! ***")
        return self.autoeval_report
