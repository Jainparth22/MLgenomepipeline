"""
Automated Test Suite for Genome Analysis Pipeline.
Compatible with both `python -m unittest` and `pytest`.
"""

import unittest
import numpy as np
import pandas as pd
from src.preprocessor import DataPreprocessor
from src.assembler import AssemblyQualityAssessor
from src.variant_caller import example_annotated_variants
from src.dataset import create_sample_dataset
from src.predictor import PathogenicityPredictor, baselines


class TestGenomePipeline(unittest.TestCase):

    def test_data_preprocessor(self):
        df = DataPreprocessor(min_quality_score=20, min_length=4).preprocess(
            ['ATCG', 'GC', 'AAAAAA', 'TTTTT'], [30, 30, 30, 5])
        self.assertEqual(list(df['sequence']), ['ATCG', 'AAAAAA'])

    def test_preprocessor_needs_a_quality_per_read(self):
        with self.assertRaises(ValueError):
            DataPreprocessor().preprocess(['ATCG'])
        with self.assertRaises(ValueError):
            DataPreprocessor().preprocess(['ATCG', 'GGGG'], [30])

    def test_n50_l50_calculation(self):
        # Deterministic contig lengths: [50, 30, 20] -> Total = 100, Half = 50.
        res = AssemblyQualityAssessor.calculate_n50_l50([50, 30, 20])
        self.assertEqual(res['total_length'], 100)
        self.assertEqual(res['N50'], 50)
        self.assertEqual(res['L50'], 1)

        # [30, 25, 25, 20] -> Total = 100, Half = 50.
        # Contig 30 (cum 30), Contig 25 (cum 55 >= 50) -> N50 = 25, L50 = 2.
        res2 = AssemblyQualityAssessor.calculate_n50_l50([30, 25, 25, 20])
        self.assertEqual(res2['N50'], 25)
        self.assertEqual(res2['L50'], 2)

    def test_gc_content(self):
        # 'ATGC' -> 2 GC out of 4 bases = 0.50
        gc = AssemblyQualityAssessor.calculate_gc_content(['ATGC'])
        self.assertEqual(gc, 0.50)

        # 'GGCC' -> 4 GC out of 4 bases = 1.00
        gc_full = AssemblyQualityAssessor.calculate_gc_content(['GGCC'])
        self.assertEqual(gc_full, 1.00)

    def test_example_variant_table(self):
        self.assertEqual(list(example_annotated_variants().columns), ['CHROM', 'POS', 'REF', 'ALT', 'ANNOTATION'])

    def test_dataset_generation(self):
        n_samples = 500
        df = create_sample_dataset(n_samples=n_samples, random_seed=42)
        self.assertEqual(len(df), n_samples)
        required_cols = ['CHROM', 'POS', 'REF', 'ALT', 'AF', 'DP', 'QUAL', 'CADD_PHRED', 'SIFT_score', 'PolyPhen_score', 'is_pathogenic']
        for col in required_cols:
            self.assertIn(col, df.columns)
        self.assertTrue(set(df['is_pathogenic'].unique()).issubset({0, 1}))

    def test_splits_are_disjoint_and_scaled_on_training_rows_only(self):
        df = create_sample_dataset(n_samples=1000, random_seed=42)
        split = PathogenicityPredictor().prepare_data(df)

        self.assertEqual((len(split.y_train), len(split.y_val), len(split.y_test)), (640, 160, 200))
        rows = [tuple(r) for part in (split.X_train, split.X_val, split.X_test) for r in part]
        self.assertEqual(len(set(rows)), 1000)
        np.testing.assert_allclose(split.X_train.mean(axis=0), 0, atol=1e-9)
        self.assertFalse(np.allclose(split.X_test.mean(axis=0), 0, atol=1e-9))

    def test_predictions_are_scaled_exactly_once(self):
        df = create_sample_dataset(n_samples=600, random_seed=42)
        predictor = PathogenicityPredictor()
        split = predictor.prepare_data(df)
        predictor.build_model(split.X_train.shape[1])
        predictor.train_model(split, epochs=2)

        # Raw rows through predict() must score the same as their scaled form.
        raw = pd.DataFrame(predictor.scaler.inverse_transform(split.X_test), columns=predictor.FEATURES)
        np.testing.assert_allclose(predictor.predict(raw), predictor.predict_scaled(split.X_test), atol=1e-5)

        metrics = predictor.evaluate(split)
        self.assertTrue(all(0 <= metrics[k] <= 1 for k in ('accuracy', 'roc_auc', 'recall', 'precision')))

    def test_history_is_only_what_was_trained(self):
        predictor = PathogenicityPredictor()
        split = predictor.prepare_data(create_sample_dataset(n_samples=600, random_seed=42))
        predictor.build_model(split.X_train.shape[1])
        predictor.train_model(split, epochs=2)
        if predictor.use_tf:
            self.assertEqual(len(predictor.history['loss']), 2)
        else:
            self.assertIsNone(predictor.history)

    def test_always_benign_baseline_finds_nothing(self):
        split = PathogenicityPredictor().prepare_data(create_sample_dataset(n_samples=1000))
        majority = baselines(split)['Always benign']
        self.assertEqual(majority['recall'], 0)
        self.assertAlmostEqual(majority['accuracy'], 1 - split.y_test.mean())
        self.assertAlmostEqual(majority['roc_auc'], 0.5)

if __name__ == '__main__':
    unittest.main()
