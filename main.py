"""
Command-line entry point.

Part 1 walks through placeholder genomics stages. Part 2 trains and evaluates a
classifier on synthetic data. The two parts are not connected.
Not for clinical or research use.
"""

import argparse
import json
import os
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def parse_args():
    parser = argparse.ArgumentParser(
        description="Variant pathogenicity classifier on synthetic data (a learning project).")
    parser.add_argument("--samples", type=int, default=10000, help="synthetic variants to generate (default: 10000)")
    parser.add_argument("--epochs", type=int, default=50, help="maximum epochs, TensorFlow only (default: 50)")
    parser.add_argument("--batch-size", type=int, default=32, help="training batch size (default: 32)")
    parser.add_argument("--no-plot", action="store_true", help="save plots without opening windows")
    parser.add_argument("--output-dir", default="outputs", help="where plots and metrics.json go (default: outputs)")
    return parser.parse_args()


def print_table(results):
    columns = ["accuracy", "roc_auc", "average_precision", "recall", "precision"]
    print(f"{'model':34}" + "".join(f"{c:>19}" for c in columns))
    for name, metrics in results.items():
        print(f"{name:34}" + "".join(f"{metrics[c]:19.3f}" for c in columns))


def main():
    args = parse_args()
    if args.no_plot:
        os.environ["MPLBACKEND"] = "Agg"  # must be set before matplotlib is imported

    from src.assembler import AssemblyQualityAssessor, GenomeAssembler
    from src.dataset import create_sample_dataset
    from src.predictor import PathogenicityPredictor, baselines
    from src.preprocessor import DataPreprocessor
    from src.variant_caller import example_annotated_variants
    from src.visualizer import Visualizer

    print("=" * 80)
    print("VARIANT PATHOGENICITY DEMO - synthetic data, not for clinical use")
    print("=" * 80)

    print("\n--- Part 1: genomics stages (SIMULATED, built-in examples) ---")
    reads = DataPreprocessor().preprocess()
    contigs = GenomeAssembler().assemble(reads)
    AssemblyQualityAssessor().assess(contigs)
    print("\n[SIMULATED] Example variant table (fixed rows, nothing was called):")
    print(example_annotated_variants().to_string(index=False))

    print("\n--- Part 2: classifier on synthetic variants ---")
    data = create_sample_dataset(n_samples=args.samples)
    predictor = PathogenicityPredictor()
    split = predictor.prepare_data(data)
    predictor.build_model(input_shape=split.X_train.shape[1])
    predictor.train_model(split, epochs=args.epochs, batch_size=args.batch_size)

    results = {predictor.name: predictor.evaluate(split), **baselines(split)}
    print(f"\n[+] Test set: {len(split.y_test)} variants, {int(split.y_test.sum())} pathogenic")
    print_table(results)

    probabilities = predictor.predict_scaled(split.X_test)
    visualizer = Visualizer(output_dir=args.output_dir)
    show = not args.no_plot
    visualizer.plot_training_history(predictor.history, show=show)
    visualizer.plot_predictions_distribution(probabilities, y_true=split.y_test, show=show)
    visualizer.plot_roc_curve(split.y_test, probabilities, show=show)
    visualizer.plot_confusion_matrix(split.y_test, probabilities, show=show)

    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump({
            "data": "synthetic", "samples": args.samples,
            "test_samples": len(split.y_test), "test_pathogenic": int(split.y_test.sum()),
            "epochs_run": len(predictor.history["loss"]) if predictor.history else None,
            "results": results,
        }, handle, indent=2)
        handle.write("\n")
    print(f"\n[+] Metrics written to {metrics_path}")


if __name__ == "__main__":
    main()
