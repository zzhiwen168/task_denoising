import anndata as ad
import numpy as np
import scipy.sparse as sp

## VIASH START
par = {
    "input_train": "resources_test/task_denoising/cxg_immune_cell_atlas/train.h5ad",
    "output": "output_wave0_smoke.h5ad",
}
meta = {
    "name": "wave0_smoke",
}
## VIASH END

print("Load input data", flush=True)
input_train = ad.read_h5ad(par["input_train"])
X = input_train.layers["counts"]
if sp.issparse(X):
    X = X.toarray()
X = np.asarray(X, dtype=np.float64)

# Global empirical-Bayes mean shrinkage preserving total count scale
lib = X.sum(axis=1, keepdims=True)
total_sum = float(X.sum())
gene_probs = X.sum(axis=0, keepdims=True) / max(total_sum, 1e-12)
alpha = 0.25
denoised = (1.0 - alpha) * X + alpha * (lib @ gene_probs)
denoised = np.clip(denoised, 0.0, None).astype(np.float32)

output = ad.AnnData(
    obs=input_train.obs[[]].copy(),
    var=input_train.var[[]].copy(),
    layers={"denoised": denoised},
    uns={
        "dataset_id": input_train.uns["dataset_id"],
        "method_id": meta["name"],
    },
)

print("Write output AnnData", flush=True)
output.write_h5ad(par["output"], compression="gzip")
