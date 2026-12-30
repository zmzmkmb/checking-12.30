#!/usr/bin/env python3
"""构建结构化供需双塔特征缓存 `embeddings_structured_io.npz` 与 `api_io_schema.json`。

离线提取官方 451 个 API 的：
1. 4 类通用功能角色 (Auth / Search_List / Get_Detail / Mutate)
2. 必填入参 (req_params)、全部入参 (all_params) 与成功返回字段 (ret_fields)
3. 结构化 API 卡片向量 api_card_vecs (451, 1024)、入参向量 api_in_vecs (451, 1024)、
   出参向量 api_out_vecs (451, 1024) 以及全局字段词表向量 field_vecs (V, 1024)
4. 并在 test_challenge (已跑 17 题) 与 test_normal (168 题) 上对比 api_card_vecs vs api_raw_vecs 零样本召回。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ROLE_NAMES = ("Auth", "Search_List", "Get_Detail", "Mutate")


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
    ]


@torch.no_grad()
def encode_texts(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    texts: list[str],
    device: torch.device,
    batch_size: int = 32,
    max_length: int = 384,
) -> np.ndarray:
    all_vecs: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        out = model(**enc)
        pooled = last_token_pool(out.last_hidden_state, enc["attention_mask"])
        pooled = F.normalize(pooled.float(), p=2, dim=1)
        all_vecs.append(pooled.cpu().numpy().astype(np.float32))
    return np.concatenate(all_vecs, axis=0)


def infer_api_role(api_name: str, method: str, desc: str) -> str:
    n = api_name.lower()
    m = method.upper()
    d = desc.lower()
    if any(k in n for k in ("login", "logout", "signup", "register", "verify", "token", "password", "auth")):
        return "Auth"
    if m in ("POST", "PUT", "PATCH", "DELETE") or any(
        k in n for k in ("create", "add", "update", "edit", "delete", "remove", "send", "place", "pay", "request", "cancel", "follow", "unfollow", "like", "unlike", "play", "pause", "download", "upload", "move", "copy", "rename", "complete")
    ):
        return "Mutate"
    if any(k in n for k in ("search", "list", "browse", "filter", "find", "history", "feed", "recommendations", "trending")) or "list of" in d or "search" in d:
        return "Search_List"
    return "Get_Detail"


def _extract_dict_keys(obj: Any, out: list[str], seen: set[str], depth: int = 0) -> None:
    if depth > 4:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k).strip()
            if ks and ks not in seen and not ks.startswith("_"):
                seen.add(ks)
                out.append(ks)
            _extract_dict_keys(v, out, seen, depth + 1)
    elif isinstance(obj, list) and obj:
        _extract_dict_keys(obj[0], out, seen, depth + 1)


def parse_api_docs(appworld_data: Path, api_ids: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    raw_by_api: dict[str, dict[str, Any]] = {}
    for path in sorted((appworld_data / "api_docs" / "standard").glob("*.json")):
        app = path.stem
        payload = json.loads(path.read_text(encoding="utf-8"))
        for name, item in payload.items():
            raw_by_api[f"{app}.{name}"] = item

    records: list[dict[str, Any]] = []
    field_vocab: list[str] = []
    field_seen: set[str] = set()

    for api_id in api_ids:
        item = raw_by_api[api_id]
        app, name = api_id.split(".", 1)
        method = str(item.get("method", "GET"))
        desc = " ".join(str(item.get("description", "")).split())[:200]
        role = infer_api_role(name, method, desc)

        req_params: list[str] = []
        all_params: list[str] = []
        for p in item.get("parameters", []):
            pname = str(p.get("name", "")).strip()
            if not pname:
                continue
            all_params.append(pname)
            if p.get("required"):
                req_params.append(pname)
            if pname not in field_seen:
                field_seen.add(pname)
                field_vocab.append(pname)

        ret_fields: list[str] = []
        ret_seen: set[str] = set()
        succ_schema = item.get("response_schemas", {}).get("success", {})
        _extract_dict_keys(succ_schema, ret_fields, ret_seen)
        for rf in ret_fields:
            if rf not in field_seen:
                field_seen.add(rf)
                field_vocab.append(rf)

        req_text = ", ".join(f"{p}*" for p in req_params) if req_params else "none"
        opt_params = [p for p in all_params if p not in set(req_params)]
        if opt_params:
            req_text_full = req_text + "; optional: " + ", ".join(opt_params[:8])
        else:
            req_text_full = req_text
        ret_text = ", ".join(ret_fields[:12]) if ret_fields else "status"

        card_text = (
            f"App: {app} | API: {app}.{name} | Role: {role}\n"
            f"Requires: {req_text_full}\n"
            f"Provides: {ret_text}\n"
            f"Description: {desc}"
        )
        in_text = f"API input parameters required for {app}.{name}: {', '.join(all_params) if all_params else 'none'}"
        out_text = f"API output fields returned by {app}.{name}: {', '.join(ret_fields[:16]) if ret_fields else 'none'}"

        records.append(
            {
                "api_id": api_id,
                "app": app,
                "name": name,
                "role": role,
                "role_idx": ROLE_NAMES.index(role),
                "req_params": req_params,
                "all_params": all_params,
                "ret_fields": ret_fields,
                "card_text": card_text,
                "in_text": in_text,
                "out_text": out_text,
            }
        )
    return records, field_vocab


def eval_zeroshot_recall(
    api_ids: list[str],
    task_ids: list[str],
    task_vecs: np.ndarray,
    cand_vecs: np.ndarray,
    run_dir: Path,
    label: str,
) -> None:
    ac_p = run_dir / "api_calls.jsonl"
    if not ac_p.exists():
        return
    t2i = {t: i for i, t in enumerate(task_ids)}
    needed_by_task: dict[str, set[str]] = {}
    for l in ac_p.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("is_supervisor"):
            continue
        tid = r["task_id"]
        tool = str(r.get("tool_id", ""))
        if tool in api_ids:
            needed_by_task.setdefault(tid, set()).add(tool)

    seen_apps = {"file_system", "phone", "simple_note", "spotify", "venmo", "api_docs"}
    t_norm = task_vecs / np.maximum(1e-8, np.linalg.norm(task_vecs, axis=1, keepdims=True))
    c_norm = cand_vecs / np.maximum(1e-8, np.linalg.norm(cand_vecs, axis=1, keepdims=True))

    cnt = {"all": [0, 0, 0], "seen": [0, 0, 0], "unseen": [0, 0, 0], "amazon": [0, 0, 0]}
    for tid, tools in needed_by_task.items():
        if tid not in t2i:
            continue
        scores = t_norm[t2i[tid]] @ c_norm.T
        order = np.argsort(-scores).tolist()
        top32 = {api_ids[i] for i in order[:32]}
        top8 = {api_ids[i] for i in order[:8]}
        for tool in tools:
            app = tool.split(".", 1)[0]
            bs = ["all", "seen" if app in seen_apps else "unseen"]
            if app == "amazon":
                bs.append("amazon")
            for b in bs:
                cnt[b][0] += 1
                cnt[b][1] += int(tool in top32)
                cnt[b][2] += int(tool in top8)
    print(f"  [{label}] ", end="")
    for b in ["all", "seen", "unseen", "amazon"]:
        n, r32, r8 = cnt[b]
        if n > 0:
            print(f"{b}(n={n}): @32={r32/n*100:.1f}%/@8={r8/n*100:.1f}%  ", end="")
    print("")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--base-npz", type=str, default="appworld_v2/data_store/3_caches/qwen3_emb_0.6b/embeddings_all_splits.npz")
    p.add_argument("--appworld-data", type=str, default="external/SAGE/appworld/data")
    p.add_argument("--out-npz", type=str, default="appworld_v2/data_store/3_caches/qwen3_emb_0.6b/embeddings_structured_io.npz")
    p.add_argument("--out-schema", type=str, default="appworld_v2/data_store/3_caches/qwen3_emb_0.6b/api_io_schema.json")
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    npz = np.load(args.base_npz)
    api_ids = [str(x) for x in npz["api_ids"].tolist()]
    api_raw_vecs = npz["api_vecs"].astype(np.float32)
    task_ids = [str(x) for x in npz["task_ids"].tolist()]
    task_vecs = npz["task_vecs"].astype(np.float32)

    records, field_vocab = parse_api_docs(Path(args.appworld_data), api_ids)
    role_onehot = np.zeros((len(records), len(ROLE_NAMES)), dtype=np.float32)
    for i, rec in enumerate(records):
        role_onehot[i, rec["role_idx"]] = 1.0

    print(f"Loaded {len(records)} APIs, {len(field_vocab)} unique I/O field names.")
    print(f"Loading Qwen3-Embedding-0.6B from {args.model_dir} on {args.device} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side="left")
    device = torch.device(args.device)
    model = AutoModel.from_pretrained(args.model_dir, local_files_only=True).to(device)
    model.eval()

    api_card_vecs = encode_texts(model, tokenizer, [r["card_text"] for r in records], device, batch_size=32, max_length=384)
    api_in_vecs = encode_texts(model, tokenizer, [r["in_text"] for r in records], device, batch_size=32, max_length=128)
    api_out_vecs = encode_texts(model, tokenizer, [r["out_text"] for r in records], device, batch_size=32, max_length=128)
    field_texts = [f"API data field name: {f.replace('_', ' ')}" for f in field_vocab]
    field_vecs = encode_texts(model, tokenizer, field_texts, device, batch_size=64, max_length=32)

    # Blend normalized raw + card for maximum robustness check
    blend_vecs = api_raw_vecs + api_card_vecs
    blend_vecs = blend_vecs / np.maximum(1e-8, np.linalg.norm(blend_vecs, axis=1, keepdims=True))

    out_npz = Path(args.out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        api_ids=np.array(api_ids),
        task_ids=np.array(task_ids),
        task_vecs=task_vecs,
        api_raw_vecs=api_raw_vecs,
        api_card_vecs=api_card_vecs,
        api_in_vecs=api_in_vecs,
        api_out_vecs=api_out_vecs,
        api_role_onehot=role_onehot,
        field_vocab=np.array(field_vocab),
        field_vecs=field_vecs,
    )
    Path(args.out_schema).write_text(
        json.dumps({"role_names": list(ROLE_NAMES), "apis": records, "field_vocab": field_vocab}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved {out_npz} and {args.out_schema}")

    print("\n=== Zero-Shot Recall Comparison (Step 0) ===")
    for name, rdir in [
        ("test_challenge_17", Path("trajectories/qwen4-35b-a3b/tc102_qwen4_high_offline_3loss_e2e_zerohp_kl1")),
        ("test_normal_168", Path("trajectories/qwen4-35b-a3b/test_normal_qwen4_high_offline_3loss_e2e_zerohp_kl1")),
    ]:
        if not rdir.exists():
            continue
        print(f"Dataset: {name}")
        eval_zeroshot_recall(api_ids, task_ids, task_vecs, api_raw_vecs, rdir, "api_raw_vecs ")
        eval_zeroshot_recall(api_ids, task_ids, task_vecs, api_card_vecs, rdir, "api_card_vecs")
        eval_zeroshot_recall(api_ids, task_ids, task_vecs, blend_vecs, rdir, "blend_raw+card")


if __name__ == "__main__":
    main()
