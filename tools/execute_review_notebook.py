"""Execute only the public evaluator notebook; never modify the source notebook."""
from __future__ import annotations

import argparse
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    out = args.output.resolve()
    allowed = (ROOT / "local_inputs" / "submission_checks").resolve()
    if not out.is_relative_to(allowed) or out.suffix != ".ipynb" or out.exists():
        raise ValueError("Use a new .ipynb path under local_inputs/submission_checks")
    nb = nbformat.read(ROOT / "notebooks/FINAL_REVIEW.ipynb", as_version=4)
    nbformat.validate(nb)
    NotebookClient(nb, kernel_name="python3", timeout=180, allow_errors=False,
                   resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.validate(nb)
    count = sum(cell.cell_type == "code" for cell in nb.cells)
    errors = [output for cell in nb.cells if cell.cell_type == "code"
              for output in cell.get("outputs", []) if output.get("output_type") == "error"]
    if errors:
        raise RuntimeError("Notebook execution contains errors")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Executed {count} public code cells, 0 error outputs. Source unchanged.")


if __name__ == "__main__":
    main()
