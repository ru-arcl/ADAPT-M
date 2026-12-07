# save as filter_and_reindex_by_m_minus_n.py
import json, re, sys, pathlib, argparse

PATTERN = re.compile(r".*/(\d+)-(\d+)-(\d+)-(\d+)\.jpg$")  # .../X-n-m-k.jpg

def extract_n_m(path: str):
    m = PATTERN.match(path)
    if not m:
        return None
    n = int(m.group(2))  # second token
    mm = int(m.group(3)) # third token
    return n, mm

def sample_should_drop(sample: dict, min_x: int, max_x: int) -> bool:
    """
    删除规则：
    - 如果至少有一张图片的第一个数字 X 在 [min_x, max_x] 内 -> 保留 (返回 False)
    - 否则 -> 丢弃 (返回 True)
    """
    images = sample.get("image") or sample.get("images") or []
    for p in images:
        x = extract_first_id(p)
        if x is None:
            continue
        
        # 使用传入的参数进行判断
        if min_x <= x <= max_x:
            return False   # 不删
    
    # 没有任何一张图满足条件 -> 丢弃这个样本
    return True

def load_jsonl(text: str):
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(json.loads(line))
    return out

def load_concat_json_objects(text: str):
    # 处理无分隔拼接的多个 JSON 对象
    out = []
    dec = json.JSONDecoder()
    i, N = 0, len(text)
    while i < N:
        while i < N and text[i].isspace():
            i += 1
        if i >= N:
            break
        obj, end = dec.raw_decode(text, idx=i)
        out.append(obj)
        i = end
    return out

def load_any(path: pathlib.Path):
    text = path.read_text(encoding="utf-8").strip()
    # 1) 尝试整体 JSON（数组）
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj, "array"
        # 如果是单个对象，就当成“黏连对象”的一种，继续处理
    except Exception:
        pass
    # 2) 尝试 JSONL
    try:
        return load_jsonl(text), "jsonl"
    except Exception:
        pass
    # 3) 尝试黏连对象
    try:
        items = load_concat_json_objects(text)
        if items:
            return items, "concat"
    except Exception:
        pass
    raise ValueError("Unrecognized JSON/JSONL format")

def save_like(style: str, samples, out_path: pathlib.Path):
    if style == "array":
        out_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        # jsonl 或 concat 都按 JSONL 写回更稳妥
        with out_path.open("w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False))
                f.write("\n")


def extract_first_id(path: str):
    """
    从路径中解析第一个数字 X: .../X-n-m-k.jpg -> X
    """
    m = PATTERN.match(path)
    if not m:
        return None
    return int(m.group(1))  # 第一个括号里的数字


def main():
    # python '/path/to/Code/0703_Libero_ACT_w_vla/vla_sft/data_process/4.112125_process_q_chunking_json_for_single_task.py' /path/to/liulitao_data/q_chunking_in_libero_data_h200/q-chunking-libero_10_389.jsonl /path/to/liulitao_data/q_chunking_in_libero_10_single_task/libero_10_task_6/q-chunking-libero_10_task_6.jsonl --min-x 351 --max-x 389
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=str, help="input .json/.jsonl")
    ap.add_argument("output", type=str, help="filtered output path")
    
    # 新增两个参数用于控制范围
    ap.add_argument("--min-x", type=int, required=True, help="minimum value for first id (inclusive)")
    ap.add_argument("--max-x", type=int, required=True, help="maximum value for first id (inclusive)") 
    
    ap.add_argument("--start-id", type=int, default=0, help="new id starts from this value (default: 0)")
    ap.add_argument("--id-field", type=str, default="id", help="id field name (default: id)")
    args = ap.parse_args()

    in_path = pathlib.Path(args.input)
    out_path = pathlib.Path(args.output)

    samples, style = load_any(in_path)

    kept, dropped = [], []
    for s in samples:
        if sample_should_drop(s, args.min_x, args.max_x):
            dropped.append(s)
        else:
            kept.append(s)

    # 重新编号 id（保持原始顺序）
    cur = args.start_id
    for s in kept:
        s[args.id_field] = int(cur)
        cur += 1

    save_like(style, kept, out_path)

    # 打印统计与预览
    print(f"Total: {len(samples)} | Kept: {len(kept)} | Dropped: {len(dropped)} | New IDs: [{args.start_id} .. {cur-1}]")
    if dropped[:10]:
        # 预览最多 10 条被删样本的旧 id 与 (n,m)
        print("Examples dropped (old_id, [(n,m), ...]):")
        for s in dropped[:10]:
            imgs = s.get("image") or s.get("images") or []
            nms = []
            for p in imgs:
                nm = extract_n_m(p)
                if nm: nms.append(nm)
            print(s.get(args.id_field), nms)

if __name__ == "__main__":
    main()
