"""Run validation, all experiments, CSV exports, and figures in one command."""

from pathlib import Path

from experiments import execute
from visualization import create_figures


def main():
    output_dir = Path(__file__).resolve().parent / "results"
    main_runs, sensitivity_runs, runtime_rows, validation = execute(output_dir)
    create_figures(main_runs, sensitivity_runs, runtime_rows, output_dir)
    print("Gradient maximum absolute errors:")
    for function, result in validation["gradients"].items():
        print(f"  {function}: {result['maximum_absolute_error']:.3e}")
    print(f"All experiments and six figures written to {output_dir}")


if __name__ == "__main__":
    main()
