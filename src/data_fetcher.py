"""Authentic dataset downloader and streamer for ToN-IoT and VeReMi_Extension (0709)."""

from __future__ import annotations

import io
import json
import os
import re
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

TON_IOT_URL = (
    "https://huggingface.co/datasets/codymlewis/TON_IoT_network/resolve/main/train_test_network.csv"
)

VEREMI_ZENODO_RECORD = "20090854"
VEREMI_SCENARIOS_0709: List[Tuple[str, str]] = [
    ("DoS_0709.zip", "dos"),
    ("RandomPos_0709.zip", "position_faking"),
    ("DataReplay_0709.zip", "replay_time"),
    ("DoSDisruptiveSybil_0709.zip", "sybil_disruptive"),
]


class HttpRangeSlice(io.RawIOBase):
    """Seekable HTTP byte-range reader enabling selective reading from remote ZIP archives."""

    def __init__(self, url: str, start: int = 0, length: int | None = None) -> None:
        self.url = url
        self.start = start
        self.pos = 0
        if length is None:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as resp:
                total = int(resp.headers["Content-Length"])
            length = total - start
        self.size = length

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b: bytearray | memoryview) -> int:
        if self.pos >= self.size:
            return 0
        end_rel = min(self.pos + len(b) - 1, self.size - 1)
        abs_start = self.start + self.pos
        abs_end = self.start + end_rel
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={abs_start}-{abs_end}"}
        )
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = resp.read()
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < 4:
                    wait_s = int(e.headers.get("Retry-After", 10))
                    time.sleep(max(2, min(wait_s, 20)))
                else:
                    raise
            except Exception:
                if attempt < 4:
                    time.sleep(2 * (attempt + 1))
                else:
                    raise
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


def _even_quotas(available: Dict[str, int], total: int) -> Dict[str, int]:
    """Split `total` as evenly as possible over the categories without exceeding their sizes."""
    if total > sum(available.values()):
        raise ValueError(f"{total} rows requested, only {sum(available.values())} available.")
    quotas: Dict[str, int] = {}
    left = total
    for k, (name, size) in enumerate(sorted(available.items(), key=lambda kv: (kv[1], kv[0]))):
        quotas[name] = min(size, left // (len(available) - k))
        left -= quotas[name]
    return quotas


def _sample_contiguous_runs(df: pd.DataFrame, n_rows: int, rng: np.random.Generator) -> pd.DataFrame:
    """Draw n_rows from df: every session contributes in proportion to its size, as ONE uninterrupted
    run of its rows (random start), so the order of the records inside a session is preserved."""
    if n_rows >= len(df):
        return df
    sizes = df.groupby("session_id", sort=True).size()
    exact = sizes * (n_rows / len(df))
    take = np.floor(exact).astype(int)
    # Largest-remainder rounding (random tie-break) so that the total is exactly n_rows
    order = np.lexsort((rng.random(len(sizes)), -(exact - take).to_numpy()))
    take.iloc[order[: n_rows - int(take.sum())]] += 1
    runs = []
    for sid, grp in df.sort_values("capture_order").groupby("session_id", sort=True):
        k = int(take[sid])
        if k > 0:
            start = int(rng.integers(0, len(grp) - k + 1))
            runs.append(grp.iloc[start : start + k])
    return pd.concat(runs, axis=0)


def fetch_ton_iot(raw_dir: str | Path, max_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Download the ToN-IoT network dataset (Train_Test_Network, 44 columns; HuggingFace mirror of
    the UNSW Canberra release) and sample uninterrupted runs of records from its sessions."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    full_csv = raw_path / "ton_iot_full.csv"
    sampled_csv = raw_path / f"ton_iot_{max_samples}.csv"

    if sampled_csv.exists():
        return pd.read_csv(sampled_csv)

    if not full_csv.exists():
        print(f"[ToN-IoT] Downloading ToN-IoT network CSV (HuggingFace mirror of UNSW release) -> {full_csv} ...")
        urllib.request.urlretrieve(TON_IOT_URL, full_csv)

    df = pd.read_csv(full_csv, encoding="utf-8-sig", low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    # Preserve sequential packet capture index & define communication session ID
    df["capture_order"] = np.arange(len(df), dtype=np.int64)
    df["session_id"] = df["src_ip"].astype(str) + "->" + df["dst_ip"].astype(str)

    if max_samples and len(df) > max_samples:
        # Class ratio of the paper (76:24 normal:attack; the source file itself is about 24:76).
        # Attack rows are spread evenly over ALL attack types (types with fewer rows are taken fully).
        rng = np.random.default_rng(seed)
        n_normal = int(round(max_samples * 0.76))
        normal = df[df["label"] == 0]
        if n_normal > len(normal):
            raise ValueError(f"max_samples={max_samples} needs {n_normal} normal rows, only {len(normal)} exist.")
        quotas = _even_quotas(df.loc[df["label"] == 1, "type"].value_counts().to_dict(), max_samples - n_normal)
        parts = [_sample_contiguous_runs(normal, n_normal, rng)]
        parts += [_sample_contiguous_runs(df[df["type"] == t], q, rng) for t, q in sorted(quotas.items())]
        df = pd.concat(parts, axis=0).sort_values("capture_order").reset_index(drop=True)
        assert len(df) == max_samples and df["capture_order"].is_unique

    df.to_csv(sampled_csv, index=False)
    print(
        f"[ToN-IoT] Saved {len(df)} rows ({df['label'].value_counts().to_dict()}) -> {sampled_csv}"
    )
    return df


def _parse_veremi_trace_filename(fname: str) -> Tuple[int, int] | None:
    """Extract (sender_vehicle_id, attacker_code) from traceJSON-<sender>-<mod>-A<atk>-..."""
    base = fname.split("/")[-1]
    m = re.match(r"traceJSON-(\d+)-\d+-A(\d+)-", base)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


VEREMI_RUN_LENGTH = 20  # messages per uninterrupted run (our choice; must exceed the TCN window of 8)


def _veremi_archive(zip_name: str, raw_path: Path) -> Path:
    """Local path of a VeReMi_Extension archive (0.5-0.7 GB each); downloaded from Zenodo if missing.
    Set the environment variable VEREMI_ZIP_DIR to reuse archives stored outside data/raw."""
    folder = Path(os.environ.get("VEREMI_ZIP_DIR", raw_path / "veremi_0709_zips"))
    target = folder / zip_name
    if not target.exists():
        folder.mkdir(parents=True, exist_ok=True)
        url = f"https://zenodo.org/api/records/{VEREMI_ZENODO_RECORD}/files/{zip_name}/content"
        print(f"[VeReMi_Extension] Downloading {zip_name} from Zenodo #{VEREMI_ZENODO_RECORD} ...")
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.replace(target)
    return target


def _weighted_order(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random order without replacement in which larger weights tend to come first."""
    return np.argsort(-np.log(rng.random(len(weights))) / weights, kind="stable")


def _sample_veremi_hour(
    z_in: zipfile.ZipFile, tag: str, hour: str, n_normal: int, n_attack: int, rng: np.random.Generator
) -> List[Dict[str, object]]:
    """
    Sample one simulated hour. A "conversation" is everything one receiver heard from one sender.
    Conversations are drawn at random (probability proportional to their length) and contribute one
    uninterrupted run of up to VEREMI_RUN_LENGTH messages. Labels come from the attacker code in the
    sender's trace-file name (A0 = normal); messages of senders without a trace file are not used.
    """
    traces = {}
    attacker: Dict[int, int] = {}
    for name in sorted(z_in.namelist()):
        parsed = _parse_veremi_trace_filename(name)
        if parsed is not None:
            traces[parsed[0]] = name
            attacker[parsed[0]] = parsed[1]

    talks: Dict[int, List[Tuple[int, int, int]]] = {0: [], 1: []}  # label -> (receiver, sender, length)
    for rx in sorted(traces):
        senders = re.findall(rb'"type":\s*3\b[^\n]*?"sender":\s*(\d+)', z_in.read(traces[rx]))
        for sender, length in sorted(Counter(map(int, senders)).items()):
            if sender in attacker:
                talks[int(attacker[sender] != 0)].append((rx, sender, length))

    chosen: Dict[int, Dict[int, Tuple[int, int]]] = {}  # receiver -> sender -> (start, length)
    for label, quota in ((0, n_normal), (1, n_attack)):
        lengths = np.array([t[2] for t in talks[label]], dtype=np.float64)
        left = quota
        for k in _weighted_order(lengths, rng):
            if left == 0:
                break
            rx, sender, length = talks[label][k]
            take = min(VEREMI_RUN_LENGTH, length, left)
            chosen.setdefault(rx, {})[sender] = (int(rng.integers(0, length - take + 1)), take)
            left -= take
        if left:
            raise ValueError(f"{tag} {hour}: {left} messages missing for label {label}.")

    rows: List[Dict[str, object]] = []
    for rx, wanted in chosen.items():
        heard: Dict[int, List[dict]] = {s: [] for s in wanted}
        for line in z_in.read(traces[rx]).splitlines():
            obj = json.loads(line)
            if obj.get("type") == 3 and int(obj["sender"]) in heard:
                heard[int(obj["sender"])].append(obj)
        for sender, (start, take) in wanted.items():
            messages = sorted(heard[sender], key=lambda o: (float(o["rcvTime"]), int(o["messageID"])))
            is_attack = int(attacker[sender] != 0)
            for obj in messages[start : start + take]:
                rows.append(
                    {
                        "type": int(obj["type"]),
                        "rcvTime": float(obj["rcvTime"]),
                        "sendTime": float(obj["sendTime"]),
                        "sender": sender,
                        "senderPseudo": int(obj["senderPseudo"]),
                        "messageID": int(obj["messageID"]),
                        "pos_x": float(obj["pos"][0]),
                        "pos_y": float(obj["pos"][1]),
                        "pos_noise_x": float(obj["pos_noise"][0]),
                        "pos_noise_y": float(obj["pos_noise"][1]),
                        "spd_x": float(obj["spd"][0]),
                        "spd_y": float(obj["spd"][1]),
                        "spd_noise_x": float(obj["spd_noise"][0]),
                        "spd_noise_y": float(obj["spd_noise"][1]),
                        "acl_x": float(obj["acl"][0]),
                        "acl_y": float(obj["acl"][1]),
                        "hed_x": float(obj["hed"][0]),
                        "hed_y": float(obj["hed"][1]),
                        "receiver_id": rx,
                        "session_id": f"{tag}_{hour}_veh_{sender}",
                        "attack_type": tag if is_attack else "normal",
                        "label": is_attack,
                    }
                )
    return rows


def fetch_veremi_extension(
    raw_dir: str | Path, max_samples: int = 10000, seed: int = 42
) -> pd.DataFrame:
    """
    Sample the official VeReMi_Extension 0709 archives (Zenodo). Both simulated hours (07-08 and 08-09)
    and all four attack scenarios contribute equally; normal:attack is 70:30 as reported in the paper.
    """
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    sampled_csv = raw_path / f"veremi_ext_0709_{max_samples}.csv"

    if sampled_csv.exists():
        return pd.read_csv(sampled_csv)

    rng = np.random.default_rng(seed)
    n_parts = 2 * len(VEREMI_SCENARIOS_0709)
    n_normal = int(round(max_samples * 0.70))
    # Split the totals over the 8 scenario-hours; the first parts take the remainder
    normal_quota = [n_normal // n_parts + (k < n_normal % n_parts) for k in range(n_parts)]
    n_attack = max_samples - n_normal
    attack_quota = [n_attack // n_parts + (k < n_attack % n_parts) for k in range(n_parts)]

    rows: List[Dict[str, object]] = []
    part = 0
    for zip_name, tag in VEREMI_SCENARIOS_0709:
        with zipfile.ZipFile(_veremi_archive(zip_name, raw_path)) as z_out:
            hours = sorted(n for n in z_out.namelist() if n.endswith(".zip"))
            if len(hours) != 2:
                raise ValueError(f"{zip_name}: expected 2 hourly archives, found {len(hours)}")
            for inner_name, hour in zip(hours, ("07", "08")):
                with zipfile.ZipFile(io.BytesIO(z_out.read(inner_name))) as z_in:
                    got = _sample_veremi_hour(z_in, tag, hour, normal_quota[part], attack_quota[part], rng)
                print(f"  -> {tag} {hour}h: {len(got)} messages", flush=True)
                rows += got
                part += 1

    # Sort by sender session and reception time
    df = pd.DataFrame(rows).sort_values(["session_id", "rcvTime", "messageID"]).reset_index(drop=True)
    assert len(df) == max_samples
    df.to_csv(sampled_csv, index=False)
    print(f"[VeReMi_Extension] Saved {len(df)} rows ({df['label'].value_counts().to_dict()}) -> {sampled_csv}")
    return df
