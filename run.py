"""Выполняет solution.ipynb в новом ядре и по запросу сохраняет выводы."""

import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data"), help="Каталог с тремя исходными CSV"
    )
    parser.add_argument("--scores", type=Path, default=Path("scores/folds.json.gz"))
    parser.add_argument(
        "--save-notebook", action="store_true", help="Сохранить выводы в solution.ipynb"
    )
    args = parser.parse_args()
    os.environ["AVITO_DATA"] = str(args.data.resolve())
    os.environ["AVITO_SCORES"] = str(args.scores.resolve())
    path = Path(__file__).with_name("solution.ipynb").resolve()
    notebook = nbformat.read(path, as_version=4)
    print("Выполняю solution.ipynb в отдельном ядре Python на CPU.", flush=True)
    client = NotebookClient(notebook, timeout=600, kernel_name="python3", record_timing=False)
    client.execute(cwd=str(path.parent))
    nbformat.validate(notebook)
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            if output.output_type == "stream":
                print(output.text, end="")
            elif output.output_type == "execute_result":
                print(output.data["text/plain"])
    if args.save_notebook:
        nbformat.write(notebook, path)


if __name__ == "__main__":
    main()
