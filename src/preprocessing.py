"""Leakage-free schema separation, causal session windowing, and 80/20 split protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FORBIDDEN_COLS = {
    "label",
    "type",
    "attack_type",
    "session_id",
    "capture_order",
    "receiver_id",
    "src_ip",
    "dst_ip",
}


@dataclass
class DatasetBundle:
    """Aligned multi-modal dataset container shared identically across M1-M4."""

    dataset_name: str
    sample_ids: np.ndarray               # (N,) unique integer sample IDs
    y: np.ndarray                        # (N,) binary labels (0=normal, 1=attack)
    attack_types: np.ndarray             # (N,) string attack category for error analysis
    session_ids: np.ndarray              # (N,) vehicle / flow session identifier (used for session-disjoint splits)
    sequence_ids: np.ndarray             # (N,) time series a record belongs to (VeReMi: sender + receiver)
    timestamps: np.ndarray               # (N,) chronological ordering value
    roberta_texts: List[str]             # len N: raw log / protocol event strings for RoBERTa
    tabllm_texts: List[str]              # len N: label-free Text Template serialized tabular rows
    raw_numeric: np.ndarray              # (N, F_num) unscaled numerical features (imputed safely)
    numeric_feature_names: List[str]
    schema_manifest: Dict[str, List[str]]


def _clean_token(val: object) -> str:
    s = str(val).strip()
    if s in {"", "-", "nan", "None", "(empty)"}:
        return "none"
    return s


def _format_number(val: object) -> str:
    """Whole numbers (ports, byte counts, ...) in full; other values with 4 significant digits."""
    v = float(val)
    if np.isnan(v):
        return "missing"
    return str(int(v)) if v.is_integer() else f"{v:.4g}"


def prepare_ton_iot_bundle(df: pd.DataFrame) -> DatasetBundle:
    """Separate ToN-IoT's 44 attributes into numerical, categorical, textual, and temporal views."""
    df = df.sort_values(["session_id", "capture_order"]).reset_index(drop=True)

    numerical_cols = [
        "src_port",
        "dst_port",
        "duration",
        "src_bytes",
        "dst_bytes",
        "missed_bytes",
        "src_pkts",
        "src_ip_bytes",
        "dst_pkts",
        "dst_ip_bytes",
        "dns_qclass",
        "dns_qtype",
        "http_trans_depth",
        "http_request_body_len",
        "http_response_body_len",
        "http_status_code",
    ]
    # Categorical fields given to RoBERTa (as log text) and to TabLLM. Both language branches see the same
    # columns, so M1 and M4 differ by the TabLLM representation and not by extra information.
    categorical_cols = ["proto", "service", "conn_state", "weird_name"]
    # Remaining categorical columns: given to no branch. Which fields form the "service logs" is not stated
    # in the paper; adding these to the RoBERTa text made M1 collapse on a hold-out of the training data.
    unused_cols = [
        "dns_rcode", "dns_AA", "dns_RD", "dns_RA", "dns_rejected", "ssl_version", "ssl_cipher",
        "ssl_resumed", "ssl_established", "http_method", "http_version", "weird_notice",
    ]
    textual_cols = [
        "dns_query",
        "ssl_subject",
        "ssl_issuer",
        "http_uri",
        "http_user_agent",
        "http_orig_mime_types",
        "http_resp_mime_types",
        "weird_addl",
    ]
    temporal_cols = ["capture_order", "duration"]

    for c in numerical_cols + categorical_cols + textual_cols:
        assert c not in FORBIDDEN_COLS, f"Data leakage guard triggered on column: {c}"

    # Numeric coercion + causal forward-fill within session
    num_df = pd.DataFrame(index=df.index)
    for col in numerical_cols:
        num_df[col] = pd.to_numeric(df[col], errors="coerce")
    num_df["session_id"] = df["session_id"]
    num_df = num_df.groupby("session_id", sort=False).ffill()
    num_df = num_df.drop(columns=["session_id"], errors="ignore")

    # 1. RoBERTa input: genuine network service/application log text (DNS/HTTP/SSL/Zeek logs)
    roberta_texts: List[str] = []
    # 2. TabLLM input: Hegselmann et al. (2023) Text Template ("The <column name> is <value>.")
    tabllm_texts: List[str] = []

    readable_names = {
        "proto": "network protocol",
        "service": "application service",
        "conn_state": "connection state",
        "duration": "flow duration in seconds",
        "src_port": "source port",
        "dst_port": "destination port",
        "src_bytes": "source bytes",
        "dst_bytes": "destination bytes",
        "src_pkts": "source packets",
        "dst_pkts": "destination packets",
        "missed_bytes": "missed bytes",
        "http_status_code": "HTTP status code",
        "weird_name": "protocol anomaly notice",
        "src_ip_bytes": "source IP bytes",
        "dst_ip_bytes": "destination IP bytes",
        "dns_qclass": "DNS query class",
        "dns_qtype": "DNS query type",
        "http_trans_depth": "HTTP transaction depth",
        "http_request_body_len": "HTTP request body length",
        "http_response_body_len": "HTTP response body length",
    }
    # Every used numerical and categorical column is serialized (free-text columns go to RoBERTa)
    assert set(readable_names) == set(num_df.columns) | set(categorical_cols)
    tab_values = {
        col: [_format_number(v) for v in num_df[col]] if col in num_df.columns else [_clean_token(v) for v in df[col]]
        for col in readable_names
    }

    for i in range(len(df)):
        row = df.iloc[i]
        log_parts = [
            f"protocol {_clean_token(row['proto'])}",
            f"service {_clean_token(row['service'])}",
            f"state {_clean_token(row['conn_state'])}",
        ]
        for tcol in textual_cols:
            val = _clean_token(row[tcol])
            if val != "none":
                log_parts.append(f"{tcol.replace('_', ' ')}: {val}")
        if _clean_token(row["weird_name"]) != "none":
            log_parts.append(f"weird name: {_clean_token(row['weird_name'])}")
        roberta_texts.append(" | ".join(log_parts))

        # TabLLM Text Template strictly over structured tabular columns (NO label / attack type!)
        tabllm_texts.append(" ".join(f"The {name} is {tab_values[col][i]}." for col, name in readable_names.items()))

    schema_manifest = {
        "numerical": list(num_df.columns),
        "categorical": categorical_cols,
        "textual": textual_cols,
        "temporal": temporal_cols,
        "unused": unused_cols,
        "excluded_targets": ["label", "type"],
    }

    return DatasetBundle(
        dataset_name="ton_iot",
        sample_ids=np.arange(len(df), dtype=np.int64),
        y=df["label"].astype(np.int64).to_numpy(),
        attack_types=df["type"].astype(str).to_numpy(),
        session_ids=df["session_id"].astype(str).to_numpy(),
        sequence_ids=df["session_id"].astype(str).to_numpy(),
        timestamps=df["capture_order"].astype(np.float64).to_numpy(),
        roberta_texts=roberta_texts,
        tabllm_texts=tabllm_texts,
        raw_numeric=num_df.to_numpy(dtype=np.float32),
        numeric_feature_names=list(num_df.columns),
        schema_manifest=schema_manifest,
    )


def prepare_veremi_bundle(df: pd.DataFrame) -> DatasetBundle:
    """Separate VeReMi_Extension (0709) BSM fields into numerical, categorical, textual, and temporal views."""
    df = df.sort_values(["session_id", "rcvTime", "messageID"]).reset_index(drop=True)

    base_numerical_cols = [
        "pos_x",
        "pos_y",
        "pos_noise_x",
        "pos_noise_y",
        "spd_x",
        "spd_y",
        "spd_noise_x",
        "spd_noise_y",
        "acl_x",
        "acl_y",
        "hed_x",
        "hed_y",
    ]
    categorical_cols = ["sender", "senderPseudo"]
    temporal_cols = ["rcvTime", "sendTime", "messageID"]

    for c in base_numerical_cols + categorical_cols + temporal_cols:
        assert c not in FORBIDDEN_COLS, f"Data leakage guard triggered on column: {c}"

    num_df = df[base_numerical_cols].apply(pd.to_numeric, errors="coerce").copy()

    # Causal differences (t-1 -> t, zero future leakage) within the messages that ONE receiver
    # heard from ONE sender. Several receivers can log the same message; mixing their logs would turn
    # those copies into spurious near-zero inter-arrival times. receiver_id is used only for grouping.
    sequence_id = df["session_id"].astype(str) + "_rx_" + df["receiver_id"].astype(str)
    grp = df.groupby(sequence_id, sort=False)

    # The scenario archives replay the SAME traffic with different attacks, so one vehicle occurs in
    # several scenarios ("dos_07_veh_57", "replay_time_07_veh_57"). For session-disjoint splits it must
    # count as one vehicle: drop the scenario name, keep the simulated hour and the vehicle id.
    vehicle_id = df["session_id"].astype(str).str.extract(r"((?:\d{2}_)?veh_\d+)$", expand=False)
    assert vehicle_id.notna().all()
    dt = grp["rcvTime"].diff().fillna(1.0).clip(lower=1e-4)
    d_send = (df["rcvTime"] - df["sendTime"]).astype(np.float32)
    pseudo_changed = (grp["senderPseudo"].diff().fillna(0.0) != 0.0).astype(np.float32)
    msg_gap = grp["messageID"].diff().fillna(1.0)

    # Usable forms of the dataset's own time, message-ID and pseudonym fields (raw values would only
    # identify a vehicle or a moment). No further hand-crafted features are added.
    num_df["transit_delay"] = d_send
    num_df["inter_arrival_dt"] = dt.astype(np.float32)
    num_df["pseudonym_change_flag"] = pseudo_changed
    num_df["message_id_gap"] = msg_gap.astype(np.float32)

    # RoBERTa input for VeReMi_Extension (our assumption): the paper only says "message content", and the
    # dataset has no free text. We write the raw content fields of the message as text, without any
    # interpretation. Timing, message-ID and pseudonym differences are left to the TCN and TabLLM
    # branches; sender identities are given to no branch.
    roberta_texts: List[str] = []
    tabllm_texts: List[str] = []

    for i in range(len(df)):
        r = num_df.iloc[i]
        roberta_texts.append(
            f"BSM position {r['pos_x']:.2f} {r['pos_y']:.2f} | position noise {r['pos_noise_x']:.3f} {r['pos_noise_y']:.3f}"
            f" | speed {r['spd_x']:.2f} {r['spd_y']:.2f} | speed noise {r['spd_noise_x']:.5f} {r['spd_noise_y']:.5f}"
            f" | acceleration {r['acl_x']:.2f} {r['acl_y']:.2f} | heading {r['hed_x']:.3f} {r['hed_y']:.3f}"
        )

        sentences = [
            f"The beacon inter-arrival time is {r['inter_arrival_dt']:.3f} seconds.",
            f"The transmission delay is {r['transit_delay']:.4f} seconds.",
            f"The vehicle position x is {r['pos_x']:.2f} meters.",
            f"The vehicle position y is {r['pos_y']:.2f} meters.",
            f"The position noise x is {r['pos_noise_x']:.3f}.",
            f"The position noise y is {r['pos_noise_y']:.3f}.",
            f"The velocity x is {r['spd_x']:.2f} meters per second.",
            f"The velocity y is {r['spd_y']:.2f} meters per second.",
            f"The speed noise x is {r['spd_noise_x']:.5f}.",
            f"The speed noise y is {r['spd_noise_y']:.5f}.",
            f"The acceleration x is {r['acl_x']:.2f}.",
            f"The acceleration y is {r['acl_y']:.2f}.",
            f"The heading x is {r['hed_x']:.3f}.",
            f"The heading y is {r['hed_y']:.3f}.",
            f"The pseudonym rotation indicator is {int(r['pseudonym_change_flag'])}.",
            f"The message ID gap is {int(r['message_id_gap'])}.",
        ]
        tabllm_texts.append(" ".join(sentences))

    schema_manifest = {
        "numerical": list(num_df.columns),
        "categorical": categorical_cols,
        "textual": ["raw BSM content fields written as text (VeReMi_Extension has no free-text field)"],
        "temporal": temporal_cols,
        "excluded_targets": ["label", "attack_type"],
    }

    return DatasetBundle(
        dataset_name="veremi_ext",
        sample_ids=np.arange(len(df), dtype=np.int64),
        y=df["label"].astype(np.int64).to_numpy(),
        attack_types=df["attack_type"].astype(str).to_numpy(),
        session_ids=vehicle_id.to_numpy(),
        sequence_ids=sequence_id.to_numpy(),
        timestamps=df["rcvTime"].astype(np.float64).to_numpy(),
        roberta_texts=roberta_texts,
        tabllm_texts=tabllm_texts,
        raw_numeric=num_df.to_numpy(dtype=np.float32),
        numeric_feature_names=list(num_df.columns),
        schema_manifest=schema_manifest,
    )


def create_paper_protocol_split(
    bundle: DatasetBundle,
    seed: int,
    train_pool_ratio: float = 0.80,
    val_ratio_within_train_pool: float = 0.125,
) -> Dict[str, np.ndarray]:
    """
    PRIMARY protocol (reference-paper protocol): record-level, class-stratified 80/20 hold-out,
    repeated over the configured seeds, exactly as stated in configs/default_config.json
    ("split_protocol"). The test set is exactly 20% of the records.

    val_ratio_within_train_pool = 0 (default config): no validation subset, the whole 80% pool is used
    for training. The paper does not state whether it used one. A value > 0 carves a validation subset
    out of the training pool only (never from test). The test records do not depend on this value.

    NOTE: Because splitting is record-level, consecutive beacons/flows of the same vehicle/session
    can fall into both train and test. This is the paper's setting; the stricter session-disjoint
    protocol (create_session_disjoint_split) is run as a SUPPLEMENTARY experiment.
    """
    from sklearn.model_selection import train_test_split

    all_idx = np.arange(len(bundle.y), dtype=np.int64)
    pool_idx, test_idx = train_test_split(
        all_idx,
        test_size=1.0 - train_pool_ratio,
        stratify=bundle.y,
        random_state=seed,
        shuffle=True,
    )
    if val_ratio_within_train_pool > 0:
        train_idx, val_idx = train_test_split(
            pool_idx,
            test_size=val_ratio_within_train_pool,
            stratify=bundle.y[pool_idx],
            random_state=seed,
            shuffle=True,
        )
    else:
        train_idx, val_idx = pool_idx, np.array([], dtype=np.int64)
    train_idx, val_idx, test_idx = np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)

    assert len(set(train_idx) & set(test_idx)) == 0, "Train/Test index overlap!"
    assert len(set(val_idx) & set(test_idx)) == 0, "Val/Test index overlap!"
    assert len(set(train_idx) & set(val_idx)) == 0, "Train/Val index overlap!"
    assert len(train_idx) + len(val_idx) + len(test_idx) == len(all_idx)
    return {"train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx}


def create_split(
    bundle: DatasetBundle,
    seed: int,
    protocol: str,
    train_pool_ratio: float = 0.80,
    val_ratio_within_train_pool: float = 0.125,
) -> Dict[str, np.ndarray]:
    """Dispatch to the requested split protocol ('paper' or 'session')."""
    if protocol == "paper":
        return create_paper_protocol_split(bundle, seed, train_pool_ratio, val_ratio_within_train_pool)
    if protocol == "session":
        return create_session_disjoint_split(bundle, seed, train_pool_ratio, val_ratio_within_train_pool)
    raise ValueError(f"Unknown split protocol: {protocol}")


def create_session_disjoint_split(
    bundle: DatasetBundle,
    seed: int,
    train_pool_ratio: float = 0.80,
    val_ratio_within_train_pool: float = 0.125,
) -> Dict[str, np.ndarray]:
    """
    SUPPLEMENTARY protocol (our own, NOT the reference paper's): same 80/20 target ratio, but each
    vehicle/flow session is kept intact so no session spans train, val and test.

    Sessions are stratified by their majority attack type and greedily assigned to test/val only
    while they fit under the target row count (large sessions that would overshoot are skipped and
    go to training). This keeps the test share at or just below 20% instead of overshooting.
    """
    rng = np.random.default_rng(seed)
    df_meta = pd.DataFrame(
        {
            "idx": np.arange(len(bundle.y)),
            "session_id": bundle.session_ids,
            "y": bundle.y,
            "attack_type": bundle.attack_types,
        }
    )

    sess_df = (
        df_meta.groupby("session_id", sort=False)
        .agg(
            size=("idx", "size"),
            majority_type=("attack_type", lambda s: s.mode().iloc[0]),
        )
        .reset_index()
    )

    train_sessions: List[str] = []
    val_sessions: List[str] = []
    test_sessions: List[str] = []

    # Stratify across attack types at the session level so every split preserves class balance
    for _, grp in sess_df.groupby("majority_type", sort=False):
        shuffled = grp.iloc[rng.permutation(len(grp))]
        total_rows = int(shuffled["size"].sum())
        target_test = int(round(total_rows * (1.0 - train_pool_ratio)))
        target_val = int(round((total_rows - target_test) * val_ratio_within_train_pool))

        acc_test = 0
        acc_val = 0
        for _, s_row in shuffled.iterrows():
            sid = str(s_row["session_id"])
            sz = int(s_row["size"])
            # Assign to test/val only if the session fits under the target (no overshoot)
            if acc_test + sz <= target_test:
                test_sessions.append(sid)
                acc_test += sz
            elif acc_val + sz <= target_val:
                val_sessions.append(sid)
                acc_val += sz
            else:
                train_sessions.append(sid)

    train_idx = df_meta[df_meta["session_id"].isin(set(train_sessions))]["idx"].to_numpy(dtype=np.int64)
    val_idx = df_meta[df_meta["session_id"].isin(set(val_sessions))]["idx"].to_numpy(dtype=np.int64)
    test_idx = df_meta[df_meta["session_id"].isin(set(test_sessions))]["idx"].to_numpy(dtype=np.int64)

    # Strict leakage assertions
    assert len(set(train_idx) & set(test_idx)) == 0, "Train/Test index overlap!"
    assert len(set(val_idx) & set(test_idx)) == 0, "Val/Test index overlap!"
    assert len(set(train_idx) & set(val_idx)) == 0, "Train/Val index overlap!"
    assert len(set(bundle.session_ids[train_idx]) & set(bundle.session_ids[test_idx])) == 0, (
        "Session leakage between Train and Test!"
    )

    return {"train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx}


# Backward-compatible alias (old name used by earlier scripts)
create_session_preserving_80_20_split = create_session_disjoint_split


def build_causal_temporal_windows(
    raw_numeric: np.ndarray,
    sequence_ids: np.ndarray,
    train_idx: np.ndarray,
    window_size: int = 8,
) -> np.ndarray:
    """
    Impute & standardize numeric features using ONLY train_idx statistics, then construct
    strictly causal within-sequence sliding windows of shape (N, F_num, window_size) for TCN.
    """
    X = raw_numeric.copy().astype(np.float32)
    X[~np.isfinite(X)] = np.nan

    # Mean imputation (as in the paper), column means computed strictly on train_idx
    train_means = np.nanmean(X[train_idx], axis=0)
    train_means = np.where(np.isfinite(train_means), train_means, 0.0)
    nan_rows, nan_cols = np.where(np.isnan(X))
    X[nan_rows, nan_cols] = train_means[nan_cols]

    # Clip extreme heavy-tailed network byte spikes using strictly train_idx quantiles
    q_low = np.percentile(X[train_idx], 0.5, axis=0)
    q_high = np.percentile(X[train_idx], 99.5, axis=0)
    X = np.clip(X, q_low, q_high)

    scaler = StandardScaler()
    scaler.fit(X[train_idx])
    X_scaled = scaler.transform(X).astype(np.float32)

    n_samples, n_features = X_scaled.shape
    windows = np.zeros((n_samples, n_features, window_size), dtype=np.float32)

    # Group time-sorted rows per sequence (preserving chronological order within the sequence)
    df_s = pd.DataFrame({"pos": np.arange(n_samples), "sequence_id": sequence_ids})
    for _, grp in df_s.groupby("sequence_id", sort=False):
        idxs = grp["pos"].to_numpy()
        seq = X_scaled[idxs]  # (L, F)
        for local_t, global_i in enumerate(idxs):
            start_t = max(0, local_t - window_size + 1)
            chunk = seq[start_t : local_t + 1]  # (<=W, F)
            if len(chunk) < window_size:
                pad = np.repeat(chunk[0:1], window_size - len(chunk), axis=0)
                chunk = np.vstack([pad, chunk])
            windows[global_i] = chunk.T  # (F, W)

    return windows
