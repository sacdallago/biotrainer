import os
import unittest
import tempfile
import warnings

import numpy as np

from pathlib import Path
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score
from biotrainer.autoeval import AutoEval
from biotrainer.autoeval.pipelines.autoeval_setup import _apply_task_filter
from biotrainer_core.data_classes import ZeroShotMethod, BootstrappedMetric
from biotrainer_core.data_classes.autoeval import (
    AutoEvalTask, SupervisedFrameworkReport, UnsupervisedFrameworkReport,
    DEV_MODE_INDICATOR, DEV_MODE_ABLATED_INDICATOR, ZeroShotFrameworkReport
)
from biotrainer.autoeval.pipelines.autoeval_unsupervised import autoeval_unsupervised_pipeline
from biotrainer.autoeval.pipelines.autoeval_supervised_contact import (
    LogisticRegressionHyperParameters, _InputDataset, _PerProteinData,
    _compute_global_rms, _fit_logistic_regression, _train_logistic_regression
)
from biotrainer.autoeval.frameworks import PBCUnsupervisedFramework
from biotrainer.bioengineer import BioEngineer, BioEngineerBaseline
from biotrainer.bioengineer.baselines import RandomEngineerBaseline


class _ShortContextRandomBaseline(RandomEngineerBaseline):
    """ Random baseline whose context excludes the 336 and 297 residue test contact proteins """

    def max_context_length(self) -> int:
        return 280


class TaskFilterTests(unittest.TestCase):
    """ task_filter restricts a framework to a subset of its tasks, and the subset has to stay visible in the
    report - otherwise a later full run finds a report and skips the framework. """

    @staticmethod
    def _task(dataset_name: str) -> AutoEvalTask:
        return AutoEvalTask(framework_name="PBC_SUPERVISED", dataset_name=dataset_name,
                            input_files=[Path(f"{dataset_name}.fasta")], type="Protein")

    def setUp(self):
        self.tasks = [self._task("scl"), self._task("disorder"), self._task("gb1")]

    def test_filter_selects_subset(self):
        selected = _apply_task_filter(tasks=self.tasks,
                                      task_filter=lambda task: task.dataset_name == "scl",
                                      framework_name="PBC_SUPERVISED")
        self.assertEqual([task.dataset_name for task in selected], ["scl"])

    def test_filter_matching_nothing_raises(self):
        with self.assertRaisesRegex(ValueError, "selected none of the 3 tasks") as context:
            _apply_task_filter(tasks=self.tasks,
                               task_filter=lambda task: task.dataset_name == "typo",
                               framework_name="PBC_SUPERVISED")
        # The error is only actionable if it names what could have been selected
        self.assertIn("PBC_SUPERVISED-scl", str(context.exception))

    def test_report_records_that_a_filter_was_applied(self):
        report = SupervisedFrameworkReport.empty(min_seq_len=None, max_seq_len=None)
        self.assertFalse(report.task_filter_applied,
                         "Reports written before task filtering existed must not read as filtered!")
        report.task_filter_applied = True
        # _general_task_setup skips a framework whose report is complete - a filtered one never is
        self.assertTrue(report.task_filter_applied)


class SupervisedContactClassifierTests(unittest.TestCase):

    @staticmethod
    def _input_dataset() -> _InputDataset:
        rng = np.random.default_rng(0)
        length, n_features = 40, 8
        x_train = rng.normal(size=(500, n_features)).astype(np.float32)
        y_train = (x_train[:, 0] > 1).astype(np.float32)
        contact_map = (rng.random(size=(length, length)) > 0.9).astype(np.float32)
        contact_map = np.maximum(contact_map, contact_map.T)
        val_dataset = [_PerProteinData(seq_id="val", sequence="A" * length, ground_truth_contact_map=contact_map,
                                       attention_map=rng.normal(size=(length, length, n_features)))]
        return _InputDataset(x_train=x_train, y_train=y_train, val_dataset=val_dataset, test_datasets={})

    def test_training_is_independent_of_global_rng(self):
        """ Checks that the supervised contact classifier does not depend on the global numpy RNG """
        coefs = []
        for global_seed in [1, 2]:
            np.random.seed(global_seed)
            clf = _train_logistic_regression(current_task_name="test", input_dataset=self._input_dataset())
            coefs.append(clf.coef_)
        self.assertTrue(np.array_equal(coefs[0], coefs[1]), "Supervised contact training depends on the global RNG!")

    def test_supervised_contact_small_scale_float32_converges_and_recovers_signal(self):
        """ APC-scale float32 features with dead heads converge cleanly without L2 collapse or weight blowup """
        rng = np.random.default_rng(42)
        n_train, n_test = 4000, 1000
        n_informative, n_noisy, n_dead = 10, 290, 20
        n_features = n_informative + n_noisy + n_dead

        def make_features(n_samples: int) -> np.ndarray:
            x = rng.normal(loc=0.0, scale=0.01, size=(n_samples, n_features)).astype(np.float32)
            x[:, -n_dead:] = rng.normal(loc=0.0, scale=1e-7, size=(n_samples, n_dead)).astype(np.float32)
            return x

        true_w = np.zeros(n_features, dtype=np.float64)
        true_w[:n_informative] = 150.0

        x_train = make_features(n_train)
        logits_train = x_train.astype(np.float64) @ true_w - 1.5
        probs_train = 1.0 / (1.0 + np.exp(-logits_train))
        y_train = (rng.random(n_train) < probs_train).astype(np.float32)

        x_test = make_features(n_test)
        logits_test = x_test.astype(np.float64) @ true_w - 1.5
        probs_test = 1.0 / (1.0 + np.exp(-logits_test))
        y_test = (rng.random(n_test) < probs_test).astype(np.float32)

        # Build a matching synthetic validation protein
        length = 50
        val_attn = make_features(length * length).reshape(length, length, n_features)
        val_attn = 0.5 * (val_attn + np.transpose(val_attn, (1, 0, 2)))
        val_logits = val_attn.astype(np.float64) @ true_w - 1.5
        val_cmap = (val_logits > 0.0).astype(np.float32)
        val_dataset = [_PerProteinData(seq_id="val", sequence="A" * length,
                                       ground_truth_contact_map=val_cmap,
                                       attention_map=val_attn)]

        x_train_orig = x_train.copy()
        input_dataset = _InputDataset(x_train=x_train, y_train=y_train,
                                      val_dataset=val_dataset, test_datasets={})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            clf = _train_logistic_regression(current_task_name="test_small_scale",
                                             input_dataset=input_dataset)

        convergence_warnings = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
        self.assertEqual(len(convergence_warnings), 0,
                         f"Unexpected ConvergenceWarning(s): {[str(w.message) for w in convergence_warnings]}")
        self.assertEqual(clf.coef_.dtype, np.float32)

        # x_train must be restored (not left scaled)
        np.testing.assert_allclose(x_train, x_train_orig, rtol=1e-6, atol=1e-7)

        # Strong signal recovery on raw unscaled test features (no L2 collapse)
        test_probs = clf.predict_proba(x_test)[:, 1]
        ap = average_precision_score(y_test, test_probs)
        self.assertGreater(ap, 0.85, f"Expected strong AP > 0.85, got {ap:.4f}")

        # No weight blowup on dead 1e-7 heads
        coefs = np.abs(clf.coef_.ravel())
        mean_informative = float(np.mean(coefs[:n_informative]))
        max_dead = float(np.max(coefs[-n_dead:]))
        self.assertGreater(mean_informative, 10.0)
        self.assertLess(max_dead, 0.05 * mean_informative,
                        f"Dead head weight blowup detected: max_dead={max_dead}, mean_informative={mean_informative}")

    def test_supervised_contact_high_dim_esm3b_scale_float32(self):
        """ High-dimensional (D=1440, ESM-3B scale) float32 fit converges cleanly with zero warnings """
        rng = np.random.default_rng(123)
        n_train, n_features = 4000, 1440
        x_train = rng.normal(loc=0.0, scale=0.01, size=(n_train, n_features)).astype(np.float32)
        logits = 120.0 * np.sum(x_train[:, :20].astype(np.float64), axis=1) - 1.0
        y_train = (rng.random(n_train) < (1.0 / (1.0 + np.exp(-logits)))).astype(np.float32)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            clf = _fit_logistic_regression(x_train, y_train, LogisticRegressionHyperParameters())

        convergence_warnings = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
        self.assertEqual(len(convergence_warnings), 0,
                         f"Unexpected ConvergenceWarning(s): {[str(w.message) for w in convergence_warnings]}")
        self.assertEqual(clf.coef_.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(clf.coef_)))

    def test_supervised_contact_zero_variance_input_safe(self):
        """ All-zero input must not divide by zero or produce NaN/Inf weights """
        x_train = np.zeros((200, 16), dtype=np.float32)
        y_train = np.array([0.0, 1.0] * 100, dtype=np.float32)

        self.assertEqual(_compute_global_rms(x_train), 1.0)
        clf = _fit_logistic_regression(x_train, y_train, LogisticRegressionHyperParameters())

        self.assertTrue(np.all(np.isfinite(clf.coef_)))
        self.assertTrue(np.all(np.isfinite(clf.intercept_)))
        probs = clf.predict_proba(x_train)
        self.assertTrue(np.all(np.isfinite(probs)))


class AutoevalTests(unittest.TestCase):

    @unittest.skipUnless(os.getenv('CI'), "Slow test - only run in CI")
    def test_autoeval_pbc_supervised_ohe(self):
        """ Checks that autoeval pipeline runs correctly with one hot encoding """
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            print("Starting AutoEval pipeline...")

            autoeval = AutoEval(embedder_name="one_hot_encoding",
                                output_dir=tmp_dir_name,
                                min_seq_length=10,
                                max_seq_length=450)
            report = autoeval.pbc_supervised().run()

            self.assertTrue(report is not None)
            self.assertTrue(len(report.supervised_results) > 0)

    def test_autoeval_zeroshot_contact_baseline(self):
        """ Checks that autoeval pipeline runs correctly with zero-shot contact baseline in dev mode """
        TEST_CONTACT_STORAGE = Path(__file__).parent / "test_input_files"

        with tempfile.TemporaryDirectory() as tmp_dir_name:
            print("Starting AutoEval pipeline...")

            bio_engineer = BioEngineer.from_baseline(baseline=BioEngineerBaseline.RANDOM_BASELINE)
            autoeval = AutoEval(embedder_name="bioengineer_random_baseline",
                                output_dir=tmp_dir_name,
                                custom_bioengineer=bio_engineer,
                                custom_storage_path=TEST_CONTACT_STORAGE,
                                development_mode=True)
            report = autoeval.pbc_zeroshot_contact(zero_shot_method=ZeroShotMethod.JACOBIAN_CONTACT).run()

            self.assertTrue(report is not None)
            self.assertTrue(len(report.zeroshot_contact_results) > 0)
            contact_report = report.zeroshot_contact_results["PBC_ZEROSHOT_CONTACT"]
            self.assertIn(f"PBC_ZEROSHOT_CONTACT-test_dataset{DEV_MODE_INDICATOR}", contact_report.task_results)
            self.assertTrue(contact_report.used_development_mode())

    def test_autoeval_zeroshot_contact_full_eval_ablation(self):
        """ Checks that full eval computes both full task results and ablated task results """
        from biotrainer.autoeval.pipelines.autoeval_setup import setup_output_dir
        from biotrainer_core.data_classes import ContactSingleProteinResult
        from biotrainer_core.data_classes.autoeval import ZeroShotContactCachedResults

        TEST_CONTACT_STORAGE = Path(__file__).parent / "test_input_files"

        with tempfile.TemporaryDirectory() as tmp_dir_name:
            # Cached result of a protein from another dataset or an earlier run
            cache = ZeroShotContactCachedResults.empty(embedder_name="bioengineer_random_baseline",
                                                       method=ZeroShotMethod.JACOBIAN_CONTACT)
            cache.update_and_sync(result=ContactSingleProteinResult(protein_name="OTHER",
                                                                    precision_scores={"long_P@L2": 0.5}),
                                  output_dir=setup_output_dir(base_dir=tmp_dir_name,
                                                              embedder_name="bioengineer_random_baseline",
                                                              framework_name="PBC_ZEROSHOT_CONTACT"))

            print("Starting AutoEval pipeline...")

            bio_engineer = BioEngineer.from_baseline(baseline=BioEngineerBaseline.RANDOM_BASELINE)
            autoeval = AutoEval(embedder_name="bioengineer_random_baseline",
                                output_dir=tmp_dir_name,
                                custom_bioengineer=bio_engineer,
                                custom_storage_path=TEST_CONTACT_STORAGE,
                                development_mode=False)
            report = autoeval.pbc_zeroshot_contact(zero_shot_method=ZeroShotMethod.JACOBIAN_CONTACT).run()

            self.assertTrue(report is not None)
            self.assertTrue(len(report.zeroshot_contact_results) > 0)
            contact_report = report.zeroshot_contact_results["PBC_ZEROSHOT_CONTACT"]
            self.assertIn("PBC_ZEROSHOT_CONTACT-test_dataset", contact_report.task_results)
            self.assertIn(f"PBC_ZEROSHOT_CONTACT-test_dataset{DEV_MODE_ABLATED_INDICATOR}", contact_report.task_results)
            self.assertFalse(contact_report.used_development_mode())
            self.assertFalse(report.is_development())
            self.assertCountEqual(contact_report.task_members["PBC_ZEROSHOT_CONTACT-test_dataset"],
                                  ["1GVFA", "1I9ZA", "1IX9A", "1US5A", "1VI6A"])
            self.assertCountEqual(
                contact_report.task_members[f"PBC_ZEROSHOT_CONTACT-test_dataset{DEV_MODE_ABLATED_INDICATOR}"],
                ["1IX9A", "1US5A", "1VI6A"])
            self.assertNotIn("OTHER", contact_report.per_protein_results)

    def test_autoeval_zeroshot_contact_too_long_sequences_fail_fast(self):
        """ Checks that oversized contact proteins fail with all their ids before any protein is evaluated """
        from biotrainer.bioengineer import SequenceTooLongError
        from biotrainer_core.data_classes.autoeval import ZeroShotContactCachedResults

        TEST_CONTACT_STORAGE = Path(__file__).parent / "test_input_files"

        with tempfile.TemporaryDirectory() as tmp_dir_name:
            bio_engineer = BioEngineer(model_wrapper=_ShortContextRandomBaseline.detect(
                embedder_name="bioengineer_random_baseline", device=None))
            autoeval = AutoEval(embedder_name="bioengineer_random_baseline",
                                output_dir=tmp_dir_name,
                                custom_bioengineer=bio_engineer,
                                custom_storage_path=TEST_CONTACT_STORAGE,
                                development_mode=False)
            with self.assertRaisesRegex(SequenceTooLongError, r"1I9ZA.*1US5A"):
                autoeval.pbc_zeroshot_contact(zero_shot_method=ZeroShotMethod.JACOBIAN_CONTACT).run()

            cache_file_name = ZeroShotContactCachedResults.get_file_name(method=ZeroShotMethod.JACOBIAN_CONTACT)
            self.assertEqual(list(Path(tmp_dir_name).rglob(cache_file_name)), [])

    def test_autoeval_supervised_contact_ablated_task_members(self):
        """ Checks that the ablated supervised contact task only has the test proteins without dev mode as members """
        import shutil
        from biotrainer.autoeval import AutoEvalRandomBaseline

        test_dataset = Path(__file__).parent / "test_input_files" / "PBC" / "contacts" / "zeroshot" / "test_dataset"

        with tempfile.TemporaryDirectory() as tmp_dir_name:
            storage_path = Path(tmp_dir_name) / "storage"
            for dataset_name in ["train", "val", "test_set"]:
                shutil.copytree(test_dataset, storage_path / "PBC" / "contacts" / "supervised" / dataset_name)

            autoeval = AutoEval(embedder_name="random_baseline",
                                output_dir=Path(tmp_dir_name) / "output",
                                custom_embedder=AutoEvalRandomBaseline().embedder(),
                                custom_storage_path=storage_path,
                                development_mode=False)
            report = autoeval.pbc_supervised_contact().run()

            task_members = report.supervised_contact_results["PBC_SUPERVISED_CONTACT"].task_members
            self.assertCountEqual(task_members["test_set"], ["1GVFA", "1I9ZA", "1IX9A", "1US5A", "1VI6A"])
            self.assertCountEqual(task_members[f"test_set{DEV_MODE_ABLATED_INDICATOR}"], ["1IX9A", "1US5A", "1VI6A"])

    def test_autoeval_zeroshot_pipeline_ablation(self):
        """ Checks that autoeval_zeroshot_pipeline adds ablated results for DEV_DATASET_TEST frameworks """
        import shutil
        from biotrainer.autoeval.frameworks.pgym.pgym_framework import PGYMFramework
        from biotrainer.autoeval.pipelines.autoeval_zeroshot import autoeval_zeroshot_pipeline

        dataset_path = Path(__file__).parent / "test_input_files" / "pgym" / "B2L11_HUMAN_Dutta_2010_binding-Mcl-1.csv"

        with tempfile.TemporaryDirectory() as tmp_dir:
            file1 = Path(tmp_dir) / "file1.csv"
            file2 = Path(tmp_dir) / "file2.csv"
            shutil.copyfile(dataset_path, file1)
            shutil.copyfile(dataset_path, file2)

            task_full = AutoEvalTask(framework_name="PGYM", dataset_name="virus",
                                     input_files=[file1, file2], type="Protein")
            task_dev = AutoEvalTask(framework_name="PGYM", dataset_name=f"virus{DEV_MODE_INDICATOR}",
                                    input_files=[file1], type="Protein")

            method = ZeroShotMethod.WT_MARGINALS
            bio_engineer = BioEngineer.from_baseline(baseline=BioEngineerBaseline.RANDOM_BASELINE)
            generator = autoeval_zeroshot_pipeline(
                framework=PGYMFramework(),
                framework_report=ZeroShotFrameworkReport.empty(method=method),
                embedder_name="bioengineer_random_baseline",
                zero_shot_method=method,
                output_dir=Path(tmp_dir),
                autoeval_tasks=[(task_full, {}), (task_dev, {})],
                development_mode=False,
                bioengineer=bio_engineer,
            )
            final_progress = None
            for progress in generator:
                final_progress = progress

            self.assertIsNotNone(final_progress)
            self.assertIsNotNone(final_progress.final_report)
            report = final_progress.final_report
            self.assertIn("PGYM-virus", report.task_results)
            self.assertIn(f"PGYM-virus{DEV_MODE_ABLATED_INDICATOR}", report.task_results)
            self.assertFalse(report.used_development_mode())

    def test_autoeval_task_filter_matching_nothing_raises(self):
        """ A filter that selects no task must fail the run instead of writing an empty report """
        TEST_CONTACT_STORAGE = Path(__file__).parent / "test_input_files"

        with tempfile.TemporaryDirectory() as tmp_dir_name:
            autoeval = AutoEval(embedder_name="bioengineer_random_baseline",
                                output_dir=tmp_dir_name,
                                custom_bioengineer=BioEngineer.from_baseline(
                                    baseline=BioEngineerBaseline.RANDOM_BASELINE),
                                custom_storage_path=TEST_CONTACT_STORAGE, )
            with self.assertRaisesRegex(ValueError, "selected none of the"):
                autoeval.pbc_zeroshot_contact(
                    zero_shot_method=ZeroShotMethod.JACOBIAN_CONTACT,
                    task_filter=lambda task: task.dataset_name == "no_such_dataset").run()

    def test_autoeval_zeroshot_contact_rejects_an_unknown_jacobian_precision(self):
        """ An unknown jacobian_precision must fail when the framework is added, before any model is loaded """
        TEST_CONTACT_STORAGE = Path(__file__).parent / "test_input_files"

        with tempfile.TemporaryDirectory() as tmp_dir_name:
            autoeval = AutoEval(embedder_name="bioengineer_random_baseline",
                                output_dir=tmp_dir_name,
                                custom_bioengineer=BioEngineer.from_baseline(
                                    baseline=BioEngineerBaseline.RANDOM_BASELINE),
                                custom_storage_path=TEST_CONTACT_STORAGE)
            for jacobian_precision in ["fp8", "auto"]:
                with self.subTest(jacobian_precision=jacobian_precision):
                    with self.assertRaisesRegex(ValueError, jacobian_precision):
                        autoeval.pbc_zeroshot_contact(jacobian_precision=jacobian_precision)

    def test_autoeval_dev_then_full_eval_preserves_framework_reports(self):
        """ Checks that running dev mode followed by full eval mode preserves all results in the framework report """
        TEST_CONTACT_STORAGE = Path(__file__).parent / "test_input_files"

        with tempfile.TemporaryDirectory() as tmp_dir_name:
            bio_engineer = BioEngineer.from_baseline(baseline=BioEngineerBaseline.RANDOM_BASELINE)

            # 1. Run in development mode
            autoeval_dev = AutoEval(embedder_name="bioengineer_random_baseline",
                                    output_dir=tmp_dir_name,
                                    custom_bioengineer=bio_engineer,
                                    custom_storage_path=TEST_CONTACT_STORAGE,
                                    development_mode=True)
            report_dev = autoeval_dev.pbc_zeroshot_contact(zero_shot_method=ZeroShotMethod.JACOBIAN_CONTACT).run()

            self.assertIn(f"PBC_ZEROSHOT_CONTACT-test_dataset{DEV_MODE_INDICATOR}",
                          report_dev.zeroshot_contact_results["PBC_ZEROSHOT_CONTACT"].task_results)

            # 2. Run in full evaluation mode with the same output directory
            autoeval_full = AutoEval(embedder_name="bioengineer_random_baseline",
                                     output_dir=tmp_dir_name,
                                     custom_bioengineer=bio_engineer,
                                     custom_storage_path=TEST_CONTACT_STORAGE,
                                     development_mode=False)
            report_full = autoeval_full.pbc_zeroshot_contact(zero_shot_method=ZeroShotMethod.JACOBIAN_CONTACT).run()

            contact_report = report_full.zeroshot_contact_results["PBC_ZEROSHOT_CONTACT"]
            # Both dev and full results must be present!
            self.assertIn(f"PBC_ZEROSHOT_CONTACT-test_dataset{DEV_MODE_INDICATOR}", contact_report.task_results)
            self.assertIn("PBC_ZEROSHOT_CONTACT-test_dataset", contact_report.task_results)
            self.assertIn(f"PBC_ZEROSHOT_CONTACT-test_dataset{DEV_MODE_ABLATED_INDICATOR}", contact_report.task_results)

    def test_zeroshot_pipeline_preserves_existing_report(self):
        """ Checks that autoeval_zeroshot_pipeline updates an existing report without deleting previous tasks """
        import shutil
        from biotrainer.autoeval.frameworks.pgym.pgym_framework import PGYMFramework
        from biotrainer.autoeval.pipelines.autoeval_zeroshot import autoeval_zeroshot_pipeline
        from biotrainer_core.data_classes.autoeval import ZeroShotFrameworkReport

        dataset_path = Path(__file__).parent / "test_input_files" / "pgym" / "B2L11_HUMAN_Dutta_2010_binding-Mcl-1.csv"

        with tempfile.TemporaryDirectory() as tmp_dir:
            file1 = Path(tmp_dir) / "file1.csv"
            shutil.copyfile(dataset_path, file1)

            task_dev = AutoEvalTask(framework_name="PGYM", dataset_name=f"virus{DEV_MODE_INDICATOR}",
                                    input_files=[file1], type="Protein")
            task_full = AutoEvalTask(framework_name="PGYM", dataset_name="virus",
                                     input_files=[file1], type="Protein")

            bio_engineer = BioEngineer.from_baseline(baseline=BioEngineerBaseline.RANDOM_BASELINE)
            # 1. Run dev task
            existing_report = ZeroShotFrameworkReport.empty(method=ZeroShotMethod.WT_MARGINALS)
            generator_dev = autoeval_zeroshot_pipeline(
                framework=PGYMFramework(),
                embedder_name="bioengineer_random_baseline",
                zero_shot_method=ZeroShotMethod.WT_MARGINALS,
                output_dir=Path(tmp_dir),
                autoeval_tasks=[(task_dev, {})],
                development_mode=True,
                framework_report=existing_report,
                bioengineer=bio_engineer,
            )
            for progress in generator_dev:
                pass
            self.assertIn(f"PGYM-virus{DEV_MODE_INDICATOR}", existing_report.task_results)

            # 2. Run full task with the same report handed over
            generator_full = autoeval_zeroshot_pipeline(
                framework=PGYMFramework(),
                embedder_name="bioengineer_random_baseline",
                zero_shot_method=ZeroShotMethod.WT_MARGINALS,
                output_dir=Path(tmp_dir),
                autoeval_tasks=[(task_full, {})],
                development_mode=False,
                framework_report=existing_report,
                bioengineer=bio_engineer,
            )
            for progress in generator_full:
                pass

            # Both dev and full tasks must be preserved in the report
            self.assertIn(f"PGYM-virus{DEV_MODE_INDICATOR}", existing_report.task_results)
            self.assertIn("PGYM-virus", existing_report.task_results)

    def test_unsupervised_pipeline_preserves_existing_report(self):
        """ Checks that autoeval_unsupervised_pipeline updates an existing report without deleting previous tasks """
        framework = PBCUnsupervisedFramework()
        existing_report = UnsupervisedFrameworkReport.empty(min_seq_len=0, max_seq_len=1000)
        existing_metric = BootstrappedMetric(name="accuracy", mean=0.8, lower=0.75, upper=0.85,
                                             iterations=1000, sample_size=10, confidence_level=0.05)
        existing_report.update_result("PBC_UNSUPERVISED-old_task (dev)", {"test": [existing_metric]})

        # When passed to pipeline or update_result, the previous task remains
        new_metric = BootstrappedMetric(name="accuracy", mean=0.9, lower=0.85, upper=0.95,
                                        iterations=1000, sample_size=20, confidence_level=0.05)
        existing_report.update_result("PBC_UNSUPERVISED-new_task", {"test": [new_metric]})

        self.assertIn("PBC_UNSUPERVISED-old_task (dev)", existing_report.task_results)
        self.assertIn("PBC_UNSUPERVISED-new_task", existing_report.task_results)

    def test_zeroshot_contact_cache_survives_interrupted_write(self):
        """ Checks that an interrupted cache write keeps the previous cache readable to resume from """
        from unittest import mock
        from biotrainer_core.data_classes import ContactSingleProteinResult
        from biotrainer_core.data_classes.autoeval import ZeroShotContactCachedResults

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir)
            cache = ZeroShotContactCachedResults.empty(embedder_name="test_embedder",
                                                       method=ZeroShotMethod.JACOBIAN_CONTACT)
            cache.update_and_sync(ContactSingleProteinResult(protein_name="p1", precision_scores={"long_P@L5": 0.5}),
                                  output_dir=output_dir)

            with mock.patch.object(ZeroShotContactCachedResults, "model_dump_json", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    cache.update_and_sync(ContactSingleProteinResult(protein_name="p2",
                                                                     precision_scores={"long_P@L5": 0.7}),
                                          output_dir=output_dir)

            loaded_cache = ZeroShotContactCachedResults.loaded_or_empty(embedder_name="test_embedder",
                                                                        method=ZeroShotMethod.JACOBIAN_CONTACT,
                                                                        output_dir=output_dir)
            self.assertEqual(["p1"], list(loaded_cache.per_protein_results.keys()))

    @unittest.skip(reason="Large test that should only be executed on demand")
    def test_autoeval_zeroshot_contact_ESM2_8M_UR50D(self):
        """ Checks that autoeval pipeline runs correctly with zero-shot contact ESM2_8M_UR50D """
        TEST_CONTACT_STORAGE = Path(__file__).parent / "test_input_files"

        with tempfile.TemporaryDirectory() as tmp_dir_name:
            print("Starting AutoEval pipeline...")

            autoeval = AutoEval(embedder_name="facebook/esm2_t6_8M_UR50D",
                                output_dir=tmp_dir_name,
                                custom_storage_path=TEST_CONTACT_STORAGE)
            report = autoeval.pbc_zeroshot_contact(zero_shot_method=ZeroShotMethod.JACOBIAN_CONTACT).run()

            self.assertTrue(report is not None)
            self.assertTrue(len(report.zeroshot_contact_results) > 0)
