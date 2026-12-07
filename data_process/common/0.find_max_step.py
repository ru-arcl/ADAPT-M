# find_longest_demo.py
import argparse, os, sys, re
import h5py

DEMO_PREFIX = "demo_"

def list_hdf_files(root: str, recursive: bool):
    exts = (".hdf5", ".h5")
    files = []
    if recursive:
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if fn.lower().endswith(exts):
                    files.append(os.path.join(dirpath, fn))
    else:
        for fn in os.listdir(root):
            p = os.path.join(root, fn)
            if os.path.isfile(p) and fn.lower().endswith(exts):
                files.append(p)
    files.sort()
    return files

def infer_T(demo_grp: h5py.Group) -> int:
    """Infer sequence length T of a demo group by priority."""
    if "action" in demo_grp:
        return demo_grp["action"].shape[0]
    if "dones" in demo_grp:
        return demo_grp["dones"].shape[0]
    if "reward" in demo_grp:
        return demo_grp["reward"].shape[0]
    if "obs" in demo_grp and isinstance(demo_grp["obs"], h5py.Group):
        # take the first dataset under obs
        for _, item in demo_grp["obs"].items():
            if isinstance(item, h5py.Dataset):
                return item.shape[0]
    raise RuntimeError(f"Cannot infer T for {demo_grp.name}")

def numeric_key(name: str):
    # sort demo_12 before demo_100
    m = re.match(rf"{DEMO_PREFIX}(\d+)$", name)
    return int(m.group(1)) if m else name

def process_file(path: str):
    file_longest = {"demo": None, "T": -1}
    per_demo = []
    with h5py.File(path, "r") as f:
        if "data" not in f:
            return file_longest, per_demo  # no data group
        data = f["data"]
        demo_keys = [k for k in data.keys() if k.startswith(DEMO_PREFIX)]
        demo_keys.sort(key=numeric_key)
        for dk in demo_keys:
            try:
                T = infer_T(data[dk])
            except Exception as e:
                print(f"[warn] {os.path.basename(path)} {dk}: {e}", file=sys.stderr)
                continue
            per_demo.append((dk, T))
            if T > file_longest["T"]:
                file_longest = {"demo": dk, "T": T}
    return file_longest, per_demo

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default='/path/to/liulitao_data/Libero/foam_in_libero_data/libero_10', help="Directory containing LIBERO .hdf5 files")
    ap.add_argument("--recursive", action="store_true", help="Recurse into subdirectories")
    args = ap.parse_args()

    files = list_hdf_files(args.dir, args.recursive)
    if not files:
        print("No .hdf5/.h5 files found.", file=sys.stderr)
        sys.exit(1)

    global_best = {"file": None, "demo": None, "T": -1}
    print(f"Scanning {len(files)} file(s)...\n")

    for fp in files:
        best, _ = process_file(fp)
        fname = os.path.basename(fp)
        if best["demo"] is None:
            print(f"[skip] {fname}: no demos found")
            continue
        print(f"[file] {fname} -> longest: {best['demo']} (T={best['T']})")
        if best["T"] > global_best["T"]:
            global_best = {"file": fname, "demo": best["demo"], "T": best["T"]}

    if global_best["demo"] is None:
        print("\nNo demos detected in provided files.", file=sys.stderr)
        sys.exit(2)

    print("\n===== GLOBAL LONGEST =====")
    print(f"File: {global_best['file']}")
    print(f"Demo: {global_best['demo']}")
    print(f"T   : {global_best['T']}")

if __name__ == "__main__":
    main()


# spatial: 193
# object: 254
# 10: 505
# goal: 347
