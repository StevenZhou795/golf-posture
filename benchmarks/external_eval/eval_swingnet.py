"""Evaluate official GolfDB SwingNet (split-1 supervised) on GolfDB official_1 for RQ1 comparison."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.io import loadmat

from .prepare import EVENTS, ROOT, read_csv, write_csv
from .report_p0 import DYNAMIC_EVENTS, _load_event_rows, _paired_ci_for, _summarize_subset

# Official GolfDB MobileNetV2 + EventDetector architecture (wmcnally/golfdb)
def _conv_bn(inp: int, oup: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU6(inplace=True),
    )


def _conv_1x1_bn(inp: int, oup: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU6(inplace=True),
    )


class _InvertedResidual(nn.Module):
    def __init__(self, inp: int, oup: int, stride: int, expand_ratio: int) -> None:
        super().__init__()
        self.stride = stride
        hidden_dim = round(inp * expand_ratio)
        self.use_res_connect = self.stride == 1 and inp == oup
        if expand_ratio == 1:
            self.conv = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class _MobileNetV2(nn.Module):
    def __init__(self, width_mult: float = 1.0) -> None:
        super().__init__()
        input_channel = 32
        last_channel = 1280
        interverted_residual_setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        input_channel = int(input_channel * width_mult)
        self.last_channel = int(last_channel * width_mult) if width_mult > 1.0 else last_channel
        features: list[nn.Module] = [_conv_bn(3, input_channel, 2)]
        for t, c, n, s in interverted_residual_setting:
            output_channel = int(c * width_mult)
            for i in range(n):
                features.append(_InvertedResidual(input_channel, output_channel, s if i == 0 else 1, expand_ratio=t))
                input_channel = output_channel
        features.append(_conv_1x1_bn(input_channel, self.last_channel))
        self.features = nn.Sequential(*features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class SwingNet(nn.Module):
    def __init__(self, width_mult: float = 1.0, lstm_layers: int = 1, lstm_hidden: int = 256, bidirectional: bool = True) -> None:
        super().__init__()
        self.width_mult = width_mult
        self.lstm_layers = lstm_layers
        self.lstm_hidden = lstm_hidden
        self.bidirectional = bidirectional
        net = _MobileNetV2(width_mult=width_mult)
        self.cnn = nn.Sequential(*list(net.features.children())[:19])
        self.rnn = nn.LSTM(
            int(1280 * width_mult),
            lstm_hidden,
            lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.lin = nn.Linear(2 * lstm_hidden if bidirectional else lstm_hidden, 9)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        c_in = x.view(b * t, c, h, w)
        c_out = self.cnn(c_in).mean(3).mean(2)
        r_in = c_out.view(b, t, -1)
        r_out, _ = self.rnn(r_in)
        out = self.lin(r_out)
        return out.view(b * t, 9)


def _load_video_tensor(video_path: Path) -> torch.Tensor:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if img.shape[0] != 160 or img.shape[1] != 160:
            img = cv2.resize(img, (160, 160), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frames.append(img)
    cap.release()
    arr = np.asarray(frames, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    # (1, T, C, H, W)
    return torch.from_numpy(np.transpose(arr, (0, 3, 1, 2))).unsqueeze(0)


def eval_swingnet(
    checkpoint: Path,
    golfdb_tables: Path,
    gt_csv: Path,
    golfdb_mat: Path,
    device: str = "cuda",
) -> dict[str, Path]:
    manifest = read_csv(golfdb_tables / "manifest.frozen.csv")
    assert len(manifest) == 350, f"Expected 350 swings, got {len(manifest)}"
    man_lookup = {r["swing_id"]: r for r in manifest}

    gt_raw = read_csv(gt_csv)
    gt_by_swing: dict[str, list[dict]] = defaultdict(list)
    for g in gt_raw:
        if g["swing_id"] in man_lookup and g["event"] in EVENTS and g["status"] in ("visible", "between_frames", "official_nearest_frame"):
            gt_by_swing[g["swing_id"]].append(g)

    mat_records = loadmat(str(golfdb_mat), simplify_cells=True)["golfDB"]
    mat_by_clip = {str(int(row["id"])): row for row in mat_records}

    model = SwingNet()
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # Official GolfDB 8-event indices: 0..7 -> our EVENTS indices 1..6 (0=p1, 1=p2, 2=p3, 3=p4, 4=p5, 5=p7, 6=mid_ft, 7=finish)
    # Wait: prepare.py maps EVENTS = {'p1':1, 'p2':2, 'p3':3, 'p4':4, 'p5':5, 'p7':6} into golfDB['events'] (len 10: [start, p1..p8, end])
    # SwingNet output classes 0..7 correspond to golfDB['events'][1:9] -> so class 0=p1, 1=p2, 2=p3, 3=p4, 4=p5, 5=p7, 6=mid_ft, 7=finish!
    ev_to_cls = {"p1": 0, "p2": 1, "p3": 2, "p4": 3, "p5": 4, "p7": 5}

    sw_rows: list[dict] = []
    official_8_correct = 0
    official_8_total = 0

    with torch.no_grad():
        for sample in manifest:
            sid = sample["swing_id"]
            clip_id = sample["clip_id"]
            x = _load_video_tensor(Path(sample["path"]))
            # Chunked inference matching official eval.py (seq_length=64) to avoid OOM & match LSTM windowing if needed,
            # or full-sequence forward (official eval.py runs 64-frame chunks concatenated along time!)
            t_len = x.shape[1]
            logits_chunks = []
            for start in range(0, t_len, 64):
                chunk = x[:, start : start + 64].to(device)
                logits_chunks.append(model(chunk).cpu())
            logits = torch.cat(logits_chunks, dim=0)
            probs = torch.softmax(logits, dim=1).numpy()
            pred_8 = np.argmax(probs[:, :8], axis=0)  # 8 event indices

            # Official 8-event sanity check
            mat_ev = np.asarray(mat_by_clip[clip_id]["events"], dtype=int)
            rel_8 = mat_ev[1:9] - mat_ev[0]
            tol = int(sample["golfdb_tolerance"])
            errs_8 = np.abs(pred_8 - rel_8)
            official_8_correct += int(np.sum(errs_8 <= tol))
            official_8_total += 8

            avail = [int(pred_8[ev_to_cls[e]]) for e in EVENTS]
            ordered = all(a < b for a, b in zip(avail, avail[1:]))
            for label in gt_by_swing[sid]:
                ev = label["event"]
                pf = int(pred_8[ev_to_cls[ev]])
                lo, hi = float(label["frame_lo"]), float(label["frame_hi"])
                err = max(lo - pf, 0.0, pf - hi)
                sw_rows.append(
                    {
                        "workflow_id": "swingnet_split1_sup",
                        "swing_id": sid,
                        "source_group": sample["source_group"],
                        "event": ev,
                        "predicted_frame": pf,
                        "error_frames": err,
                        "ordered": ordered,
                        "complete_swing": str(sample["complete_swing"]).lower() == "true",
                        "official_tolerance": tol,
                    }
                )

    official_8_pce = official_8_correct / official_8_total
    print(f"SwingNet official 8-event PCE on official_1: {official_8_pce*100:.2f}% ({official_8_correct}/{official_8_total})")

    # Build summary & per-event & paired CI vs rtmw
    summary_rows: list[dict] = []
    for ev_set_name, ev_tuple in (("all_6_events", tuple(EVENTS)), ("dynamic_5_events", DYNAMIC_EVENTS)):
        sub = [r for r in sw_rows if r["event"] in ev_tuple]
        for proto, thresh in (("fixed_1", 1), ("fixed_2", 2), ("golfdb_six_official_tolerance", "official")):
            st = _summarize_subset(sub, thresh, ev_tuple)
            summary_rows.append(
                {
                    "workflow_id": "swingnet_split1_sup",
                    "training_regime": "In-domain supervised (GolfDB splits 2-4, n=1050; no skeleton/3D/T6)",
                    "event_set": ev_set_name,
                    "protocol": proto,
                    "official_8_event_pce": official_8_pce,
                    **st,
                }
            )

    per_event_rows: list[dict] = []
    for ev in EVENTS:
        sub = [r for r in sw_rows if r["event"] == ev]
        s1 = _summarize_subset(sub, 1, (ev,))
        s2 = _summarize_subset(sub, 2, (ev,))
        soff = _summarize_subset(sub, "official", (ev,))
        per_event_rows.append(
            {
                "workflow_id": "swingnet_split1_sup",
                "event": ev,
                "n_swings": s2["n_swings"],
                "pce1": s1["macro"],
                "pce2": s2["macro"],
                "official": soff["macro"],
                "median_error": s2["median_error"],
                "p90_error": s2["p90_error"],
            }
        )

    rtmw_rows = [r for r in _load_event_rows(golfdb_tables) if r["workflow_id"] == "rtmw"]
    combined = rtmw_rows + sw_rows
    ci_rows: list[dict] = []
    for ev_set_name, ev_tuple in (("all_6_events", tuple(EVENTS)), ("dynamic_5_events", DYNAMIC_EVENTS)):
        sub = [r for r in combined if r["event"] in ev_tuple]
        for proto, thresh in (("fixed_1", 1), ("fixed_2", 2), ("golfdb_six_official_tolerance", "official")):
            res = _paired_ci_for(sub, "rtmw", "swingnet_split1_sup", thresh)
            ci_rows.append({"event_set": ev_set_name, "protocol": proto, **res})

    p_sum = golfdb_tables / "T_swingnet_golfdb_split1.csv"
    p_ev = golfdb_tables / "T_swingnet_per_event.csv"
    p_ci = golfdb_tables / "T_swingnet_vs_rtmw_ci.csv"
    write_csv(p_sum, summary_rows)
    write_csv(p_ev, per_event_rows)
    write_csv(p_ci, ci_rows)
    return {"summary": p_sum, "per_event": p_ev, "ci": p_ci}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate official SwingNet baseline on GolfDB official_1")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "swingnet_1800.pth.tar")
    parser.add_argument("--golfdb-tables", type=Path, default=ROOT / "runs" / "external_eval" / "golfdb_split1_v2_tables")
    parser.add_argument("--gt", type=Path, default=ROOT / "benchmarks" / "external_eval" / "data" / "golfdb" / "events_gt.csv")
    parser.add_argument("--mat", type=Path, default=ROOT / "datasets" / "external" / "golfdb" / "golfDB.mat")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()

    res = eval_swingnet(args.checkpoint, args.golfdb_tables, args.gt, args.mat, device=args.device)
    for k, p in res.items():
        print(f"{k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
