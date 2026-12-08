import math

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

## VIASH START
par = {
    "input_train": "resources_test/task_denoising/cxg_immune_cell_atlas/train.h5ad",
    "output": "output_mcv_dual_spectral.h5ad",
    "mcv_split_p": 0.5,
    "max_t": 5,
    "lr_rank": 32,
    "seed": 0,
}
meta = {
    "name": "mcv_dual_spectral",
}
## VIASH END


def _to_dense_f32(x) -> np.ndarray:
    if sp.issparse(x):
        return x.toarray().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def _log1p_cp10k_np(x: np.ndarray) -> np.ndarray:
    rs = x.sum(axis=1, keepdims=True)
    scale = np.where(rs > 0, 10000.0 / np.where(rs > 0, rs, 1.0), 0.0)
    return np.log1p(np.clip(x, 0.0, None) * scale)


def _split_molecules_binomial(counts: np.ndarray, p: float = 0.5, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    c_int = np.rint(np.clip(counts, 0.0, None)).astype(np.int64)
    a = rng.binomial(c_int, p)
    b = c_int - a
    return a.astype(np.float32), b.astype(np.float32)


def _fit_lowrank_softmax_poisson(
    counts: np.ndarray,
    rank: int = 32,
    weight_decay: float = 1e-3,
    n_steps: int = 250,
    lr: float = 0.08,
    seed: int = 0,
    dev: torch.device | None = None,
) -> np.ndarray:
    """Memory-bounded row-chunked Low-Rank Softmax-Poisson factorization (<2 GB VRAM even at 30k x 30k)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = dev if dev is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X = np.asarray(counts, dtype=np.float32)
    n_cells, n_genes = X.shape
    r = max(2, min(rank, n_cells - 1, n_genes - 1))

    lib = X.sum(axis=1, keepdims=True).astype(np.float32)
    total = float(lib.sum())
    gene_freq = (X.sum(axis=0) + 1e-2) / (total + 1e-2 * n_genes)
    b_init = np.log(gene_freq).astype(np.float32)

    with torch.no_grad():
        if dev.type == "cuda" and (n_cells * n_genes <= 160_000_000):
            X_t = torch.from_numpy(X).to(dev)
            lib_t = torch.from_numpy(lib).to(dev)
            X_log_t = torch.log1p(X_t * (10000.0 / lib_t.clamp_min(1.0)))
            X_log_t.sub_(X_log_t.mean(dim=0, keepdim=True))
            torch.manual_seed(seed)
            U, S, Vt_col = torch.svd_lowrank(X_log_t, q=min(r + 8, n_cells - 1, n_genes - 1), niter=3)
            Z_init_t = U[:, :r] * S[:r]
            V_init_t = Vt_col[:, :r].T
            del X_t, lib_t, X_log_t, U, S, Vt_col
            torch.cuda.empty_cache()
        else:
            X_log = _log1p_cp10k_np(X).astype(np.float32)
            X_log -= X_log.mean(axis=0, keepdims=True)
            svd = TruncatedSVD(n_components=r, random_state=seed)
            Z_init_t = torch.from_numpy(svd.fit_transform(X_log).astype(np.float32)).to(dev)
            V_init_t = torch.from_numpy(svd.components_.astype(np.float32)).to(dev)
            del X_log
        Z_init_t = (Z_init_t / Z_init_t.std().clamp_min(1e-6)) * 0.25
        V_init_t = (V_init_t / V_init_t.std().clamp_min(1e-6)) * 0.25

    b = torch.nn.Parameter(torch.from_numpy(b_init).to(dev))
    Z = torch.nn.Parameter(Z_init_t.clone())
    V = torch.nn.Parameter(V_init_t.clone())

    opt = torch.optim.Adam([b, Z, V], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)

    # Keep X on CPU when matrix is large so GPU VRAM stays strictly < 2 GB
    keep_x_gpu = (dev.type == "cuda") and (n_cells * n_genes <= 80_000_000)
    X_gpu = torch.from_numpy(X).to(dev) if keep_x_gpu else None
    row_chunk = 2048 if (n_cells * n_genes > 60_000_000) else n_cells
    inv_total = 1.0 / max(total, 1.0)

    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        for s_i in range(0, n_cells, row_chunk):
            e_i = min(s_i + row_chunk, n_cells)
            x_blk = X_gpu[s_i:e_i] if keep_x_gpu else torch.from_numpy(X[s_i:e_i]).to(dev, non_blocking=True)
            log_q = F.log_softmax(Z[s_i:e_i] @ V + b, dim=1)
            nll_chunk = -(x_blk * log_q).sum() * inv_total
            nll_chunk.backward()
        reg = weight_decay * (Z.pow(2).mean() + V.pow(2).mean())
        reg.backward()
        opt.step()
        sched.step()

    mu = np.empty((n_cells, n_genes), dtype=np.float32)
    with torch.no_grad():
        for s_i in range(0, n_cells, row_chunk):
            e_i = min(s_i + row_chunk, n_cells)
            q = F.softmax(Z[s_i:e_i] @ V + b, dim=1).cpu().numpy()
            mu[s_i:e_i] = np.clip(lib[s_i:e_i] * q, 0.0, None)
    del X_gpu, b, Z, V
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    mu_sum = float(mu.sum())
    if mu_sum > 0:
        mu *= float(total / mu_sum)
    return mu


def _compute_graph_embedding(
    counts: np.ndarray,
    n_pcs: int,
    graph_space: str,
    seed: int,
    dev: torch.device,
) -> np.ndarray:
    X = np.asarray(counts, dtype=np.float32)
    n_cells, n_genes = X.shape
    k_pc = max(2, min(n_pcs, n_cells - 1, n_genes - 1))
    if dev.type == "cuda" and (n_cells * n_genes <= 300_000_000):
        with torch.no_grad():
            Xt = torch.from_numpy(X).to(dev)
            rs = Xt.sum(dim=1, keepdim=True).clamp_min(1.0)
            if graph_space == "sqrt":
                X_vs = torch.sqrt((Xt / rs).clamp_min(0.0) * 10000.0)
            else:
                X_vs = torch.log1p((Xt / rs).clamp_min(0.0) * 10000.0)
            del Xt
            X_vs.sub_(X_vs.mean(dim=0, keepdim=True))
            torch.manual_seed(seed)
            q_dim = min(k_pc + 10, n_cells - 1, n_genes - 1)
            U, S, _ = torch.svd_lowrank(X_vs, q=q_dim, niter=3)
            emb = (U[:, :k_pc] * S[:k_pc]).cpu().numpy().astype(np.float32)
            del X_vs, U, S
            torch.cuda.empty_cache()
            return emb

    if graph_space == "sqrt":
        rs = X.sum(axis=1, keepdims=True)
        rs = np.where(rs > 0, rs, 1.0)
        X_vs = np.sqrt(np.clip(X / rs, 0.0, None) * 10000.0).astype(np.float32)
    else:
        X_vs = _log1p_cp10k_np(X).astype(np.float32)
    X_vs -= X_vs.mean(axis=0, keepdims=True)
    svd = TruncatedSVD(n_components=k_pc, random_state=seed)
    return svd.fit_transform(X_vs).astype(np.float32)


def _build_markov_operator(
    counts: np.ndarray,
    n_pcs: int,
    n_neighbors: int,
    decay: float,
    graph_space: str,
    seed: int,
    emb_cache: dict,
    dev: torch.device,
) -> sp.csr_matrix:
    key = (id(counts), graph_space, n_pcs, seed)
    if key not in emb_cache:
        emb_cache[key] = _compute_graph_embedding(counts, n_pcs=n_pcs, graph_space=graph_space, seed=seed, dev=dev)
    emb = emb_cache[key]

    n_cells = emb.shape[0]
    k_nn = min(n_neighbors, max(2, n_cells - 1))
    nn = NearestNeighbors(n_neighbors=k_nn, metric="euclidean", n_jobs=-1)
    nn.fit(emb)
    dists, idxs = nn.kneighbors(emb)

    bw_idx = max(1, min(k_nn - 1, int(round(k_nn * 0.33))))
    sigma = np.maximum(dists[:, bw_idx : bw_idx + 1], 1e-6)
    weights = np.exp(-np.power(dists / sigma, decay))

    rows = np.repeat(np.arange(n_cells), k_nn)
    cols = idxs.ravel()
    W = sp.csr_matrix((weights.ravel(), (rows, cols)), shape=(n_cells, n_cells), dtype=np.float32)
    W = 0.5 * (W + W.T)
    rs = np.asarray(W.sum(axis=1)).ravel()
    rs = np.where(rs > 0, rs, 1.0)
    return (sp.diags(1.0 / rs) @ W).tocsr()


def _csr_to_torch_sparse(mat: sp.csr_matrix, dev: torch.device) -> torch.Tensor:
    coo = mat.tocoo()
    idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=dev)
    val = torch.tensor(coo.data, dtype=torch.float32, device=dev)
    return torch.sparse_coo_tensor(idx, val, size=coo.shape, device=dev).coalesce()


def _fwd_t(P_raw: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "linear":
        return P_raw * 10000.0
    elif mode == "sqrt":
        return torch.sqrt(P_raw * 10000.0)
    return torch.log1p(P_raw * 10000.0)


def _inv_t(Y: torch.Tensor, mode: str) -> torch.Tensor:
    Y = Y.clamp_min(0.0)
    if mode == "linear":
        return Y / 10000.0
    elif mode == "sqrt":
        return (Y * Y) / 10000.0
    return torch.expm1(Y) / 10000.0


def _solve_gram_qp(G: np.ndarray, c: np.ndarray, sum_to_one: bool) -> np.ndarray:
    K = G.shape[0]
    scale = max(float(np.trace(G)) / K, 1e-8)
    G_n = G / scale + 1e-4 * np.eye(K)
    c_n = c / scale
    cons = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}] if sum_to_one else ()
    res = minimize(
        lambda w: 0.5 * float(w @ G_n @ w) - float(c_n @ w),
        x0=np.full(K, 1.0 / K),
        jac=lambda w: G_n @ w - c_n,
        bounds=[(0.0, 2.0)] * K,
        constraints=cons,
        method="SLSQP" if sum_to_one else "L-BFGS-B",
    )
    w = np.clip(res.x, 0.0, None)
    if w.sum() <= 1e-8:
        w = np.zeros(K)
        w[min(2, K - 1)] = 1.0
    if sum_to_one:
        w = w / w.sum()
    return w


@torch.no_grad()
def _fit_spectral_poly_chunked(
    P_sp: torch.Tensor,
    P_raw_A: np.ndarray,
    P_raw_B: np.ndarray,
    gene_freq_A: np.ndarray,
    mode: str,
    max_t: int,
    sum_to_one: bool,
    dev: torch.device,
    g_chunk: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact gene-chunked polynomial spectral solver: identical math with <2 GB peak GPU VRAM."""
    n_cells, n_genes = P_raw_A.shape
    K = max_t + 1
    n_elem = float(n_cells * n_genes)
    G = np.zeros((K, K), dtype=np.float64)
    c = np.zeros(K, dtype=np.float64)

    # Pass 1: accumulate exact Gram matrix (K x K) and cross-vector (K,) over gene chunks
    for s in range(0, n_genes, g_chunk):
        e = min(s + g_chunk, n_genes)
        Y0 = _fwd_t(torch.from_numpy(P_raw_A[:, s:e]).to(dev), mode)
        YB = _fwd_t(torch.from_numpy(P_raw_B[:, s:e]).to(dev), mode)
        basis = [Y0]
        cur = Y0
        for _ in range(max_t):
            cur = torch.sparse.mm(P_sp, cur)
            basis.append(cur)
        for i in range(K):
            bi = basis[i]
            c[i] += float((bi * YB).sum().item())
            for j in range(i, K):
                val = float((bi * basis[j]).sum().item())
                G[i, j] += val
                if j != i:
                    G[j, i] += val
        del basis, Y0, YB, cur

    G /= n_elem
    c /= n_elem
    w = _solve_gram_qp(G, c, sum_to_one=sum_to_one)

    # Pass 2: apply solved polynomial weights over gene chunks into CPU float32 matrix
    P_hat = np.empty((n_cells, n_genes), dtype=np.float32)
    row_sums = np.zeros((n_cells, 1), dtype=np.float64)
    for s in range(0, n_genes, g_chunk):
        e = min(s + g_chunk, n_genes)
        cur = _fwd_t(torch.from_numpy(P_raw_A[:, s:e]).to(dev), mode)
        Y_hat = torch.zeros_like(cur)
        for idx, wt in enumerate(w):
            if idx > 0:
                cur = torch.sparse.mm(P_sp, cur)
            if wt > 0:
                Y_hat.add_(cur, alpha=float(wt))
        Ph = _inv_t(Y_hat, mode)
        row_sums[:, 0] += Ph.sum(dim=1).cpu().numpy()
        P_hat[:, s:e] = Ph.cpu().numpy()
        del cur, Y_hat, Ph

    zero_rows = (row_sums[:, 0] <= 1e-12)
    safe_rs = np.where(zero_rows, 1.0, row_sums[:, 0]).astype(np.float32)[:, None]
    P_hat /= safe_rs
    if np.any(zero_rows):
        P_hat[zero_rows] = gene_freq_A[0]
    return P_hat, w


@torch.no_grad()
def _apply_spectral_poly_chunked(
    P_sp: torch.Tensor,
    P_raw_X: np.ndarray,
    gene_freq_X: np.ndarray,
    cfg: dict,
    dev: torch.device,
    g_chunk: int = 4096,
) -> np.ndarray:
    n_cells, n_genes = P_raw_X.shape
    mode = cfg["mode"]
    w = cfg["w"]
    eps_s = float(cfg["eps"])
    P_hat = np.empty((n_cells, n_genes), dtype=np.float32)
    row_sums = np.zeros((n_cells, 1), dtype=np.float64)
    for s in range(0, n_genes, g_chunk):
        e = min(s + g_chunk, n_genes)
        cur = _fwd_t(torch.from_numpy(P_raw_X[:, s:e]).to(dev), mode)
        Y_hat = torch.zeros_like(cur)
        for idx, wt in enumerate(w):
            if idx > 0:
                cur = torch.sparse.mm(P_sp, cur)
            if wt > 0:
                Y_hat.add_(cur, alpha=float(wt))
        Ph = _inv_t(Y_hat, mode)
        row_sums[:, 0] += Ph.sum(dim=1).cpu().numpy()
        P_hat[:, s:e] = Ph.cpu().numpy()
        del cur, Y_hat, Ph

    zero_rows = (row_sums[:, 0] <= 1e-12)
    safe_rs = np.where(zero_rows, 1.0, row_sums[:, 0]).astype(np.float32)[:, None]
    P_hat /= safe_rs
    if np.any(zero_rows):
        P_hat[zero_rows] = gene_freq_X[0]
    if eps_s > 0.0:
        P_hat *= (1.0 - eps_s)
        P_hat += eps_s * gene_freq_X
    return P_hat


@torch.no_grad()
def _eval_q_chunked(
    Q_cpu: np.ndarray,
    B_cpu: np.ndarray,
    lib_A_t: torch.Tensor,
    scale_ab: float,
    P_raw_B_cpu: np.ndarray,
    dev: torch.device,
    eps_s: float = 0.0,
    gene_freq_A: np.ndarray | None = None,
    g_chunk: int = 4096,
) -> tuple[float, float]:
    """Exact gene-chunked MCV MSE & Poisson Deviance evaluation (<1 GB GPU VRAM)."""
    n_cells, n_genes = Q_cpu.shape
    mse_sum = 0.0
    dev_sum = 0.0
    for s in range(0, n_genes, g_chunk):
        e = min(s + g_chunk, n_genes)
        q_c = torch.from_numpy(Q_cpu[:, s:e]).to(dev)
        if eps_s > 0.0 and gene_freq_A is not None:
            gf_c = torch.from_numpy(gene_freq_A[:, s:e]).to(dev)
            q_c = (1.0 - eps_s) * q_c + eps_s * gf_c
        b_c = torch.from_numpy(B_cpu[:, s:e]).to(dev)
        pb_c = torch.from_numpy(P_raw_B_cpu[:, s:e]).to(dev)
        mse_sum += float(((torch.log1p(q_c * 10000.0) - torch.log1p(pb_c * 10000.0)) ** 2).sum().item())
        mu_sc = (q_c * lib_A_t) * scale_ab
        log_mu = torch.log(mu_sc + 1e-6)
        b_log_b = torch.where(b_c > 0, b_c * torch.log(b_c + 1e-6), torch.zeros_like(b_c))
        dev_sum += float((2.0 * (b_log_b - b_c * log_mu - (b_c - mu_sc))).sum().item())
    n_elem = float(n_cells * n_genes)
    return mse_sum / n_elem, dev_sum / n_elem


@torch.no_grad()
def _eval_blend_chunked(
    Q1_cpu: np.ndarray,
    Q2_cpu: np.ndarray,
    kind: str,
    alpha: float,
    B_cpu: np.ndarray,
    lib_A_t: torch.Tensor,
    scale_ab: float,
    P_raw_B_cpu: np.ndarray,
    dev: torch.device,
    g_chunk: int = 4096,
) -> tuple[float, float]:
    """Exact gene-chunked arithmetic or soft-geometric blend evaluation."""
    n_cells, n_genes = Q1_cpu.shape
    # For geometric blend we need exact row sums first
    row_sums = None
    if kind == "geo":
        rs = np.zeros((n_cells, 1), dtype=np.float64)
        for s in range(0, n_genes, g_chunk):
            e = min(s + g_chunk, n_genes)
            q1 = torch.from_numpy(Q1_cpu[:, s:e]).to(dev).clamp_min(1e-9)
            q2 = torch.from_numpy(Q2_cpu[:, s:e]).to(dev).clamp_min(1e-9)
            qg = torch.pow(q1, 1.0 - alpha) * torch.pow(q2, alpha)
            rs[:, 0] += qg.sum(dim=1).cpu().numpy()
        row_sums = torch.from_numpy(np.maximum(rs, 1e-12).astype(np.float32)).to(dev)

    mse_sum = 0.0
    dev_sum = 0.0
    for s in range(0, n_genes, g_chunk):
        e = min(s + g_chunk, n_genes)
        q1 = torch.from_numpy(Q1_cpu[:, s:e]).to(dev)
        q2 = torch.from_numpy(Q2_cpu[:, s:e]).to(dev)
        if kind == "arith":
            q_c = (1.0 - alpha) * q1 + alpha * q2
        else:
            q_c = (torch.pow(q1.clamp_min(1e-9), 1.0 - alpha) * torch.pow(q2.clamp_min(1e-9), alpha)) / row_sums
        b_c = torch.from_numpy(B_cpu[:, s:e]).to(dev)
        pb_c = torch.from_numpy(P_raw_B_cpu[:, s:e]).to(dev)
        mse_sum += float(((torch.log1p(q_c * 10000.0) - torch.log1p(pb_c * 10000.0)) ** 2).sum().item())
        mu_sc = (q_c * lib_A_t) * scale_ab
        log_mu = torch.log(mu_sc + 1e-6)
        b_log_b = torch.where(b_c > 0, b_c * torch.log(b_c + 1e-6), torch.zeros_like(b_c))
        dev_sum += float((2.0 * (b_log_b - b_c * log_mu - (b_c - mu_sc))).sum().item())
    n_elem = float(n_cells * n_genes)
    return mse_sum / n_elem, dev_sum / n_elem


def mcv_dual_spectral_denoise(
    counts: np.ndarray,
    mcv_split_p: float = 0.5,
    max_t: int = 5,
    lr_rank: int = 32,
    seed: int = 0,
) -> np.ndarray:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running MCV Dual-Geometry Spectral (chunked VRAM-safe) on device={dev}, shape={counts.shape}", flush=True)

    X = np.clip(np.asarray(counts, dtype=np.float32), 0.0, None)
    n_cells, n_genes = X.shape
    total_X = float(X.sum())
    if total_X <= 0.0 or n_cells < 4 or n_genes < 2:
        return X

    g_chunk = 4096
    graph_grid = (
        (15, 1.0, "sqrt"),
        (15, 1.0, "log10k"),
        (30, 1.0, "log10k"),
        (20, 2.0, "log10k"),
    )
    eps_grid = (0.0, 0.0005, 0.002)

    A, B = _split_molecules_binomial(X, p=mcv_split_p, seed=seed)
    a_sum = float(A.sum())
    b_sum = float(B.sum())
    scale_ab = b_sum / max(a_sum, 1e-12)

    lib_A = A.sum(axis=1, keepdims=True).astype(np.float32)
    lib_A_safe = np.maximum(lib_A, 1.0)
    P_raw_A = (A / lib_A_safe).astype(np.float32)

    lib_B = B.sum(axis=1, keepdims=True).astype(np.float32)
    P_raw_B = (B / np.maximum(lib_B, 1.0)).astype(np.float32)
    gene_freq_A = ((A.sum(axis=0, keepdims=True) + 1e-3) / (a_sum + 1e-3 * n_genes)).astype(np.float32)
    lib_A_t = torch.from_numpy(lib_A).to(dev)

    base_mse, base_dev = _eval_q_chunked(P_raw_A, B, lib_A_t, scale_ab, P_raw_B, dev, g_chunk=g_chunk)

    best_mse_val = math.inf
    best_mse_cfg = None
    best_q_mse = None

    best_lin_dev = math.inf
    best_lin_cfg = None
    best_q_lin = None

    emb_cache: dict = {}
    for k_nn, dec, g_sp in graph_grid:
        P_csr = _build_markov_operator(A, 80, k_nn, dec, g_sp, seed, emb_cache, dev)
        P_sp = _csr_to_torch_sparse(P_csr, dev)

        P_norm_lin, w_lin = _fit_spectral_poly_chunked(
            P_sp, P_raw_A, P_raw_B, gene_freq_A, "linear", max_t, True, dev, g_chunk=g_chunk
        )
        for eps_s in eps_grid:
            _, dv = _eval_q_chunked(P_norm_lin, B, lib_A_t, scale_ab, P_raw_B, dev, eps_s=eps_s, gene_freq_A=gene_freq_A, g_chunk=g_chunk)
            if dv < best_lin_dev:
                best_lin_dev = dv
                best_lin_cfg = {"k": k_nn, "decay": dec, "graph_space": g_sp, "mode": "linear", "eps": eps_s, "w": w_lin.tolist()}
                best_q_lin = ((1.0 - eps_s) * P_norm_lin + eps_s * gene_freq_A).astype(np.float32) if eps_s > 0 else P_norm_lin.copy()
        del P_norm_lin

        for mode in ("sqrt", "log10k"):
            P_norm_vs, w_vs = _fit_spectral_poly_chunked(
                P_sp, P_raw_A, P_raw_B, gene_freq_A, mode, max_t, False, dev, g_chunk=g_chunk
            )
            for eps_s in (0.0, 0.0005):
                mv, _ = _eval_q_chunked(P_norm_vs, B, lib_A_t, scale_ab, P_raw_B, dev, eps_s=eps_s, gene_freq_A=gene_freq_A, g_chunk=g_chunk)
                if mv < best_mse_val:
                    best_mse_val = mv
                    best_mse_cfg = {"k": k_nn, "decay": dec, "graph_space": g_sp, "mode": mode, "eps": eps_s, "w": w_vs.tolist()}
                    best_q_mse = ((1.0 - eps_s) * P_norm_vs + eps_s * gene_freq_A).astype(np.float32) if eps_s > 0 else P_norm_vs.copy()
            del P_norm_vs
        del P_sp
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    mu_lr_A = _fit_lowrank_softmax_poisson(A, rank=lr_rank, seed=seed, dev=dev)
    q_lr_A = mu_lr_A / lib_A_safe
    q_lr_A /= np.maximum(q_lr_A.sum(axis=1, keepdims=True), 1e-12)
    del mu_lr_A

    best_pois_dev = best_lin_dev
    best_lr_beta = 0.0
    for beta in (0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0):
        _, dv = _eval_blend_chunked(best_q_lin, q_lr_A, "arith", beta, B, lib_A_t, scale_ab, P_raw_B, dev, g_chunk=g_chunk)
        if dv < best_pois_dev:
            best_pois_dev = dv
            best_lr_beta = beta

    best_q_pois = q_lr_A if best_lr_beta >= 1.0 else (
        best_q_lin if best_lr_beta <= 0.0 else ((1.0 - best_lr_beta) * best_q_lin + best_lr_beta * q_lr_A).astype(np.float32)
    )
    del best_q_lin, q_lr_A

    mse_span = max(base_mse - best_mse_val, 1e-6)
    dev_span = max(base_dev - best_pois_dev, 1e-6)

    best_pareto = -1e9
    best_fuse = ("arith", 0.5)
    for alpha in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        m1, d1 = _eval_blend_chunked(best_q_mse, best_q_pois, "arith", alpha, B, lib_A_t, scale_ab, P_raw_B, dev, g_chunk=g_chunk)
        s1 = 0.5 * ((base_mse - m1) / mse_span) + 0.5 * ((base_dev - d1) / dev_span)
        if s1 > best_pareto:
            best_pareto = s1
            best_fuse = ("arith", alpha)
        if 0.0 < alpha < 1.0:
            m2, d2 = _eval_blend_chunked(best_q_mse, best_q_pois, "geo", alpha, B, lib_A_t, scale_ab, P_raw_B, dev, g_chunk=g_chunk)
            s2 = 0.5 * ((base_mse - m2) / mse_span) + 0.5 * ((base_dev - d2) / dev_span)
            if s2 > best_pareto:
                best_pareto = s2
                best_fuse = ("geo", alpha)

    del A, B, P_raw_A, P_raw_B, best_q_mse, best_q_pois, lib_A_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print(f"Selected MCV config: mse_head={best_mse_cfg['mode']}(k={best_mse_cfg['k']}), lin_head=k{best_lin_cfg['k']}, lr_beta={best_lr_beta}, fusion={best_fuse}", flush=True)

    # Final refit on FULL counts X
    lib_X = X.sum(axis=1, keepdims=True).astype(np.float32)
    lib_X_safe = np.maximum(lib_X, 1.0)
    P_raw_X = (X / lib_X_safe).astype(np.float32)
    gene_freq_X = ((X.sum(axis=0, keepdims=True) + 1e-3) / (total_X + 1e-3 * n_genes)).astype(np.float32)

    emb_cache_X: dict = {}

    def _run_spectral_full(cfg: dict) -> np.ndarray:
        P_csr_X = _build_markov_operator(X, 80, cfg["k"], cfg["decay"], cfg["graph_space"], seed, emb_cache_X, dev)
        P_sp_X = _csr_to_torch_sparse(P_csr_X, dev)
        out_q = _apply_spectral_poly_chunked(P_sp_X, P_raw_X, gene_freq_X, cfg, dev, g_chunk=g_chunk)
        del P_sp_X
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return out_q

    fuse_kind, alpha = best_fuse
    q_mse_X = _run_spectral_full(best_mse_cfg) if alpha < 1.0 else None
    if alpha > 0.0:
        q_lin_X = _run_spectral_full(best_lin_cfg) if best_lr_beta < 1.0 else None
        if best_lr_beta > 0.0:
            mu_lr_X = _fit_lowrank_softmax_poisson(X, rank=lr_rank, seed=seed, dev=dev)
            q_lr_X = mu_lr_X / lib_X_safe
            q_lr_X /= np.maximum(q_lr_X.sum(axis=1, keepdims=True), 1e-12)
            del mu_lr_X
            q_pois_X = q_lr_X if best_lr_beta >= 1.0 else ((1.0 - best_lr_beta) * q_lin_X + best_lr_beta * q_lr_X).astype(np.float32)
            del q_lin_X, q_lr_X
        else:
            q_pois_X = q_lin_X
    else:
        q_pois_X = None

    if alpha <= 0.0:
        q_final = q_mse_X
    elif alpha >= 1.0:
        q_final = q_pois_X
    elif fuse_kind == "arith":
        q_final = ((1.0 - alpha) * q_mse_X + alpha * q_pois_X).astype(np.float32)
    else:
        q_final = (np.power(np.maximum(q_mse_X, 1e-9), 1.0 - alpha) * np.power(np.maximum(q_pois_X, 1e-9), alpha)).astype(np.float32)
        q_final /= np.maximum(q_final.sum(axis=1, keepdims=True), 1e-12)

    final = np.clip(q_final * lib_X, 0.0, None).astype(np.float32)
    f_sum = float(final.sum())
    if f_sum > 0:
        final *= float(total_X / f_sum)
    return np.nan_to_num(final, nan=0.0, posinf=0.0, neginf=0.0)


print("Load data", flush=True)
input_train = ad.read_h5ad(par["input_train"])
X = _to_dense_f32(input_train.layers["counts"])

output = ad.AnnData(
    obs=input_train.obs[[]],
    var=input_train.var[[]],
    uns={
        "dataset_id": input_train.uns["dataset_id"],
        "method_id": meta["name"],
    },
)
del input_train

print("Run MCV Dual-Geometry Spectral denoising", flush=True)
denoised = mcv_dual_spectral_denoise(
    X,
    mcv_split_p=float(par["mcv_split_p"]),
    max_t=int(par["max_t"]),
    lr_rank=int(par["lr_rank"]),
    seed=int(par["seed"]),
)
output.layers["denoised"] = denoised

print("Write output data", flush=True)
output.write_h5ad(par["output"], compression="gzip")
