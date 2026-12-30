"""Reconstruct the two classification layouts and optionally extract features on CUDA."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

GROUPS = [[8, 18, 33], [22, 24, 32], [28, 41, 47], [50, 59, 12], [54, 56, 58]]
PROMPT_HASH = "85db2b9797f6283e1e5e1145a58427a3aab92e43ab1a6ee78987ef0f3808c71c"


def prompts(folder, meta):
    cats = json.loads((folder / "categories.json").read_text(encoding="utf8"))
    with (folder / "test.csv").open(encoding="utf8", newline="") as f:
        rows_csv = list(csv.DictReader(f))

    def bank_prompt(row_idx, triplet, shift):
        names = [cats[i].lower().replace("_", " ").rstrip("?") for i in triplet]
        # Exact format of bank/prepare.py: letter k gets intent (shift + i) % 3
        # So semantic intent `label` appears at printed letter `(label - shift) % 3`
        options = "\n".join(
            f"{k}. {names[(shift + i) % 3]}" for i, k in enumerate("ABC")
        )
        return (
            "Choose the closest support intent for the customer message.\n"
            f"Message: {rows_csv[row_idx]['text']}\n"
            f"{options}\n"
            "Reply with just the letter A, B or C."
        )

    rows = meta["row"]
    if len(set(rows)) != 600 or any(
        rows_csv[i]["category"] != cats[GROUPS[g][y]]
        for i, g, y in zip(rows, meta["group"], meta["label"], strict=True)
    ):
        raise ValueError("Row IDs or labels differ")
    views = [
        [
            bank_prompt(i, GROUPS[g], shift)
            for i, g in zip(rows, meta["group"], strict=True)
        ]
        for shift in (0, 1)
    ]
    if (
        hashlib.sha256(json.dumps(views, ensure_ascii=True).encode()).hexdigest()
        != PROMPT_HASH
    ):
        raise ValueError("Prompts differ from original inputs")
    print(
        "Verified 1,200 prompts.",
        len({rows_csv[i]["text"] for i in rows}),
        "unique texts.",
    )
    return views


NAME = "mistralai/Mistral-7B-Instruct-v0.2"
REV = "f34bdf28eac2f42ef39caa783a0790ca99ba9bc8"


def load_mistral():
    import transformers as tr
    from safetensors import safe_open
    from huggingface_hub import hf_hub_download

    cfg = dict(revision=REV)
    tok = tr.AutoTokenizer.from_pretrained(NAME, padding_side="left", **cfg)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    ids = [tok.encode(k, add_special_tokens=False) for k in "ABCD"]
    assert all(len(a) == 1 for a in ids), f"Non-single token IDs: {ids}"
    model = tr.AutoModel.from_pretrained(
        NAME,
        torch_dtype=torch.float16,
        device_map={"": "cuda:0"},
        use_safetensors=True,
        **cfg,
    ).eval()
    idx_file = hf_hub_download(NAME, "model.safetensors.index.json", **cfg)
    shard = json.loads(Path(idx_file).read_text())["weight_map"]["lm_head.weight"]
    with safe_open(hf_hub_download(NAME, shard, **cfg), framework="pt") as f:
        head = (
            torch.cat([f.get_slice("lm_head.weight")[a[0] : a[0] + 1] for a in ids])
            .half()
            .cuda()
            .float()
        )
    print(
        f"Loaded Mistral-7B: layers={len(model.layers)}, hidden={model.config.hidden_size}, ids={ids}",
        flush=True,
    )
    return tok, model, head


def extract_split(
    tok, model, head, prompts, tap_layers, batch_size=16, n_classes=4, tag=""
):
    chats = [
        tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        for q in prompts
    ]
    lens = [len(tok.encode(c, add_special_tokens=False)) for c in chats]
    order = np.argsort(lens)
    inv_order = np.argsort(order)
    sorted_chats = [chats[i] for i in order]

    captured = {}
    handles = []
    for L in tap_layers:

        def make_hook(layer_id):
            def hook(module, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                captured[layer_id] = hs[:, -1, :].float()

            return hook

        handles.append(model.layers[L - 1].register_forward_hook(make_hook(L)))

    w_inp = tok(
        sorted_chats[:batch_size],
        padding=True,
        return_tensors="pt",
        add_special_tokens=False,
    ).to("cuda")
    _ = model(**w_inp, use_cache=False)
    torch.cuda.synchronize()

    Z_list, H_last_list, ms_list = [], [], []
    H_lists = {L: [] for L in tap_layers}

    for start in range(0, len(sorted_chats), batch_size):
        batch = sorted_chats[start : start + batch_size]
        inp = tok(
            batch, padding=True, return_tensors="pt", add_special_tokens=False
        ).to("cuda")
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        out = model(**inp, use_cache=False)
        h_last = out.last_hidden_state[:, -1, :].float()
        z = h_last @ head[:n_classes].T
        b.record()
        b.synchronize()
        ms_list.append(a.elapsed_time(b))
        Z_list.append(z.cpu().numpy())
        H_last_list.append(h_last.cpu().numpy().astype(np.float16))
        for L in tap_layers:
            H_lists[L].append(captured[L].cpu().numpy().astype(np.float16))

    for h in handles:
        h.remove()

    Z = np.concatenate(Z_list, axis=0)[inv_order]
    H_last = np.concatenate(H_last_list, axis=0)[inv_order]
    res = {
        "z": Z,
        "h_last": H_last,
        "ms_total": np.array([sum(ms_list)], dtype=np.float64),
    }
    for L in tap_layers:
        res[f"h_{L}"] = np.concatenate(H_lists[L], axis=0)[inv_order]
    print(
        f"  [{tag}] n={len(prompts)}, total_gpu={sum(ms_list) / 1000:.2f}s, mean_len={np.mean(lens):.1f}",
        flush=True,
    )
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("banking_data", type=Path)
    parser.add_argument(
        "--output", type=Path, help="New .npz file. Without it, only verify prompts."
    )
    args = parser.parse_args()
    with np.load(
        Path(__file__).resolve().parents[1] / "data/classifier.npz", allow_pickle=False
    ) as d:
        meta = {k: d[k] for k in ("row", "group", "label")}
    views = prompts(args.banking_data, meta)
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        import torch

        with torch.no_grad():
            tok, model, head = load_mistral()
            for i, view in enumerate(views):
                result = extract_split(
                    tok, model, head, view, [20], batch_size=16, n_classes=3, tag=str(i)
                )
                meta[f"p{i}_z"] = result["z"]
                meta[f"p{i}_h20"] = result["h_20"]
        with args.output.open("xb") as f:
            np.savez_compressed(f, **meta)
