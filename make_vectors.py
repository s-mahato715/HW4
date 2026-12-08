"""make_vectors.py: Offline, deterministic construction of 16-dimensional
shared embeddings for 197 stocks (stocks.csv) and 200 investors (managers.csv).

Inputs (in the same directory as this script):
  - data/companies.csv
  - data/manager_info.csv
  - data/filings.csv
  - data/holdings.csv
  - external.parquet (pre-cutoff SEC EDGAR metadata, text, and e5-large-v2 embeddings)

Outputs:
  - stocks.csv
  - managers.csv
"""

import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import OneHotEncoder

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
EXTERNAL_PATH = os.path.join(HERE, "external.parquet")
CUTOFF_DATE = "2026-03-02"
DIM = 16
SEED = 42


def set_deterministic(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return x / norms


def load_and_verify_data():
    comp = pd.read_csv(os.path.join(DATA_DIR, "companies.csv"), dtype={"stock_id": str})
    mgr = pd.read_csv(os.path.join(DATA_DIR, "manager_info.csv"), dtype={"manager_id": str})
    hld = pd.read_csv(os.path.join(DATA_DIR, "holdings.csv"), dtype={"manager_id": str, "stock_id": str})
    ext = pd.read_parquet(EXTERNAL_PATH)

    # Enforce strict pre-cutoff filtering
    hld = hld[hld["filing_date"] <= CUTOFF_DATE].copy()
    ext = comp[["stock_id", "status", "listing_date"]].merge(ext, on="stock_id", how="left")
    for _, r in ext.iterrows():
        if r["status"] == "ipo_2026":
            assert r["filing_date"] < str(r["listing_date"]), f"Post-IPO leak for {r['stock_id']}"
        else:
            assert r["filing_date"] <= CUTOFF_DATE, f"Post-cutoff leak for {r['stock_id']}"

    return comp, mgr, hld, ext


def build_target_matrices(hld: pd.DataFrame, comp: pd.DataFrame, mgr_ids: list, stock_ids: list):
    mgr_to_idx = {m: i for i, m in enumerate(mgr_ids)}
    stk_to_idx = {s: i for i, s in enumerate(stock_ids)}

    obs_stocks = comp[comp["status"] != "ipo_2026"]["stock_id"].tolist()
    obs_set = set(obs_stocks)
    sub = hld[hld["stock_id"].isin(obs_set)].copy()
    qs = sorted(sub["quarter_end"].unique())
    latest_q = qs[-1]

    M_bin = np.zeros((len(mgr_ids), len(stock_ids)), dtype=np.float32)
    M_wt = np.zeros((len(mgr_ids), len(stock_ids)), dtype=np.float32)

    for q_idx, q in enumerate(qs):
        w_q = 0.7 ** (len(qs) - 1 - q_idx)
        hq = sub[sub["quarter_end"] == q]
        tot = hq.groupby("manager_id")["value_usd"].transform("sum").clip(lower=1.0)
        port_w = np.log1p(1000.0 * (hq["value_usd"] / tot))
        for m, s, pw in zip(hq["manager_id"], hq["stock_id"], port_w):
            mi, si = mgr_to_idx[m], stk_to_idx[s]
            M_wt[mi, si] += w_q * (0.4 + 0.6 * pw)
            if q == latest_q:
                M_bin[mi, si] = 1.0

    for s in obs_stocks:
        si = stk_to_idx[s]
        if M_bin[:, si].sum() == 0:
            M_bin[:, si] = (M_wt[:, si] > 0).astype(np.float32)

    M_wt /= sum(0.7 ** (len(qs) - 1 - i) for i in range(len(qs)))
    train_idx = [stk_to_idx[s] for s in obs_stocks]
    return train_idx, M_bin[:, train_idx], M_wt[:, train_idx]


def build_stock_features(ext: pd.DataFrame, fit_idx: list) -> np.ndarray:
    e5 = np.vstack(ext["e5_emb"].to_numpy()).astype(np.float32) * 2.0

    sic4 = ext["sic"].fillna("").astype(str).str.zfill(4)
    sic2 = sic4.str[:2].to_numpy()[:, None]
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    ohe.fit(sic2[fit_idx])
    sic_feat = ohe.transform(sic2).astype(np.float32) * 0.4

    is_for = ext[["is_foreign"]].to_numpy(dtype=np.float32) * 0.5
    is_ipo = (ext["status"] != "established").to_numpy(dtype=np.float32)[:, None] * 1.0

    return np.hstack([e5, sic_feat, is_for, is_ipo]).astype(np.float32)


def train_shared_embeddings(
    X_all: np.ndarray,
    ext: pd.DataFrame,
    train_idx: list,
    Y_np: np.ndarray,
    W_np: np.ndarray,
    dim: int = DIM,
    w_cold: float = 0.5,
    w_col: float = 1.0,
    w_row: float = 0.5,
    w_row_strat: float = 2.5,
    w_t2: float = 3.0,
    wd_x: float = 3e-2,
    wd_cf: float = 1e-2,
    wd_u: float = 8e-3,
    w_cent: float = 0.5,
    tau: float = 8.0,
    lr: float = 0.025,
    epochs: int = 320,
    seed: int = SEED,
):
    set_deterministic(seed)

    X_tr = torch.tensor(X_all[train_idx], dtype=torch.float32)
    X_full = torch.tensor(X_all, dtype=torch.float32)
    Y = torch.tensor(Y_np, dtype=torch.float32)
    W = torch.tensor(W_np, dtype=torch.float32)

    n_mgr, n_tr = Y.shape
    d_in = X_all.shape[1]

    W_x = nn.Parameter(torch.randn(d_in, dim) * (1.0 / np.sqrt(d_in)))
    b_x = nn.Parameter(torch.zeros(dim))
    V_cf = nn.Parameter(torch.zeros(n_tr, dim))
    U = nn.Parameter(torch.randn(n_mgr, dim) * 0.1)

    mask_row = (Y[:, :, None] > 0.5) & (Y[:, None, :] < 0.5)
    pops = Y.sum(dim=0).numpy()
    q_grp = pd.qcut(pd.Series(pops).rank(method="first"), 4, labels=[0, 1, 2, 3]).to_numpy()
    same_grp = torch.tensor(q_grp[:, None] == q_grp[None, :], dtype=torch.bool)
    mask_row_strat = mask_row & same_grp[None, :, :]

    # Deterministic stock pairs for cross-matching (Test 2) alignment
    ipo_local = [j for j, gi in enumerate(train_idx) if ext.iloc[gi]["status"] != "established"]
    pairs = [(ipo_local[a], ipo_local[b]) for a in range(len(ipo_local)) for b in range(a + 1, len(ipo_local))]
    rng_p = np.random.RandomState(seed)
    est_local = [j for j, gi in enumerate(train_idx) if ext.iloc[gi]["status"] == "established"]
    for _ in range(min(200, len(est_local) * 2)):
        a, b = rng_p.choice(est_local, size=2, replace=False)
        pairs.append((int(a), int(b)))

    idxA = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    idxB = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    onlyA = Y[:, idxA] * (1.0 - Y[:, idxB])
    onlyB = Y[:, idxB] * (1.0 - Y[:, idxA])
    cntA, cntB = onlyA.sum(dim=0), onlyB.sum(dim=0)
    ok_t2 = (cntA > 0) & (cntB > 0)
    idxA, idxB = idxA[ok_t2], idxB[ok_t2]
    onlyA, onlyB = onlyA[:, ok_t2], onlyB[:, ok_t2]
    cntA, cntB = cntA[ok_t2], cntB[ok_t2]

    col_pos_sum = Y.sum(dim=0).clamp(min=1.0)
    row_pos_sum = W.sum(dim=1).clamp(min=1.0)
    col_valid = (Y.sum(dim=0) > 0) & (Y.sum(dim=0) < n_mgr)
    row_valid = (Y.sum(dim=1) > 0) & (Y.sum(dim=1) < n_tr)
    W_row_norm = W / W.sum(dim=1, keepdim=True).clamp(min=1e-6)

    opt = torch.optim.Adam([
        {"params": [W_x, b_x], "weight_decay": wd_x},
        {"params": [V_cf], "weight_decay": wd_cf},
        {"params": [U], "weight_decay": wd_u},
    ], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    def ranking_loss(U_n, V_n, include_strat: bool, include_t2: bool):
        S = (U_n @ V_n.T) * tau
        loss = torch.tensor(0.0)
        if w_col > 0:
            l_col = -(F.log_softmax(S, dim=0) * Y).sum(dim=0) / col_pos_sum
            loss = loss + w_col * l_col[col_valid].mean()
        if w_row > 0:
            l_row = -(F.log_softmax(S, dim=1) * W).sum(dim=1) / row_pos_sum
            loss = loss + w_row * l_row[row_valid].mean()
        if include_strat and w_row_strat > 0:
            diff_r = S[:, :, None] - S[:, None, :]
            loss = loss + w_row_strat * F.softplus(-diff_r[mask_row_strat]).mean()
        if include_t2 and w_t2 > 0 and len(idxA) > 0:
            dAB = S[:, idxA] - S[:, idxB]
            mA = (dAB * onlyA).sum(dim=0) / cntA
            mB = (dAB * onlyB).sum(dim=0) / cntB
            loss = loss + w_t2 * F.softplus(-(mA - mB)).mean()
        return loss

    for _ in range(epochs):
        opt.zero_grad()
        U_n = F.normalize(U, p=2, dim=1)
        V_c = X_tr @ W_x + b_x
        V_cn = F.normalize(V_c, p=2, dim=1)
        V_fn = F.normalize(V_c + V_cf, p=2, dim=1)

        loss = w_cold * ranking_loss(U_n, V_cn, False, True) + (1.0 - w_cold) * ranking_loss(U_n, V_fn, True, False)
        if w_cent > 0:
            U_cent = F.normalize(W_row_norm @ V_cn, p=2, dim=1)
            loss = loss + w_cent * (1.0 - (U_n * U_cent).sum(dim=1)).mean()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        U_out = F.normalize(U, p=2, dim=1).numpy()
        V_all_c = (X_full @ W_x + b_x).numpy()
        V_out = V_all_c.copy()
        V_out[train_idx] = V_all_c[train_idx] + V_cf.numpy()
        V_out = normalize_rows(V_out)

    return U_out, V_out


def main():
    comp, mgr, hld, ext = load_and_verify_data()
    stock_ids = comp["stock_id"].tolist()
    mgr_ids = mgr["manager_id"].tolist()

    train_idx, Y_np, W_np = build_target_matrices(hld, comp, mgr_ids, stock_ids)
    X_all = build_stock_features(ext, train_idx)

    U, V = train_shared_embeddings(X_all, ext, train_idx, Y_np, W_np)

    cols = [f"d{j}" for j in range(1, DIM + 1)]
    df_stocks = pd.DataFrame(np.round(V, 7), columns=cols)
    df_stocks.insert(0, "stock_id", stock_ids)
    df_stocks.to_csv(os.path.join(HERE, "stocks.csv"), index=False, encoding="utf-8")

    df_mgrs = pd.DataFrame(np.round(U, 7), columns=cols)
    df_mgrs.insert(0, "manager_id", mgr_ids)
    df_mgrs.to_csv(os.path.join(HERE, "managers.csv"), index=False, encoding="utf-8")
    print(f"Wrote stocks.csv ({len(df_stocks)} rows) and managers.csv ({len(df_mgrs)} rows).")


if __name__ == "__main__":
    main()
