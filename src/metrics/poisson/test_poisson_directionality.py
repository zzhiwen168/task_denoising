"""Regression test verifying Poisson NLL strictly minimizes at y_pred == y_true."""
import subprocess
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np

## VIASH START
meta = {
    "executable": "./poisson",
}
## VIASH END


def _run_score(y_true_val: float, y_pred_val: float, tmpdir: Path) -> float:
    n_cells, n_genes = 16, 12
    y_true = np.full((n_cells, n_genes), y_true_val, dtype=np.float32)
    y_pred = np.full((n_cells, n_genes), y_pred_val, dtype=np.float32)
    train_sum = float(y_true.sum())

    test_path = tmpdir / f"test_{y_pred_val}.h5ad"
    pred_path = tmpdir / f"pred_{y_pred_val}.h5ad"
    out_path = tmpdir / f"out_{y_pred_val}.h5ad"

    ad.AnnData(
        layers={"counts": y_true},
        uns={"dataset_id": "unit_test", "train_sum": train_sum},
    ).write_h5ad(test_path)
    ad.AnnData(
        layers={"denoised": y_pred},
        uns={"dataset_id": "unit_test", "method_id": f"const_{y_pred_val}"},
    ).write_h5ad(pred_path)

    subprocess.run(
        [
            meta["executable"],
            "--input_test",
            str(test_path),
            "--input_prediction",
            str(pred_path),
            "--output",
            str(out_path),
        ],
        check=True,
    )
    out = ad.read_h5ad(out_path)
    return float(out.uns["metric_values"])


with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    loss_exact = _run_score(4.0, 4.0, tmp)
    loss_low = _run_score(4.0, 1.0, tmp)
    loss_high = _run_score(4.0, 8.0, tmp)
    loss_zero = _run_score(4.0, 0.0, tmp)
    print(f"Poisson NLL checks (y_true=4): mu=4 -> {loss_exact:.6f}, mu=1 -> {loss_low:.6f}, mu=8 -> {loss_high:.6f}, mu=0 -> {loss_zero:.6f}", flush=True)
    assert np.isfinite(loss_exact) and np.isfinite(loss_low) and np.isfinite(loss_high) and np.isfinite(loss_zero)
    assert loss_exact < loss_low, f"Expected loss(4,4) < loss(1,4), got {loss_exact} >= {loss_low}"
    assert loss_exact < loss_high, f"Expected loss(4,4) < loss(8,4), got {loss_exact} >= {loss_high}"
    assert loss_exact < loss_zero, f"Expected loss(4,4) < loss(0,4), got {loss_exact} >= {loss_zero}"
print("PASS: Poisson NLL argument-order directionality verified!", flush=True)
