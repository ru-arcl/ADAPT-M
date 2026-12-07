# pad_libero_hdf5_to_dir.py
import argparse, os, sys
import h5py
import numpy as np

def copy_attrs(src, dst):
    for k, v in src.attrs.items():
        dst.attrs[k] = v

def pad_array(arr: np.ndarray, max_len: int, zero_pad: bool) -> np.ndarray:
    T = arr.shape[0]
    if T >= max_len:
        return arr
    pad_shape = (max_len - T,) + arr.shape[1:]
    if zero_pad:
        pad_block = np.zeros(pad_shape, dtype=arr.dtype)
    else:
        last = arr[T-1:T]  # shape (1, ...)
        pad_block = np.repeat(last, max_len - T, axis=0)
    return np.concatenate([arr, pad_block], axis=0)

def create_like_dataset(parent: h5py.Group, name: str, data: np.ndarray, like: h5py.Dataset, compress_level=4):
    dset = parent.create_dataset(
        name,
        data=data,
        dtype=like.dtype,
        compression="gzip",
        compression_opts=compress_level,
        shuffle=True,
        chunks=True,
        maxshape=(None,) + data.shape[1:]
    )
    copy_attrs(like, dset)
    return dset

def infer_T_from_demo(demo_grp: h5py.Group) -> int:
    if "action" in demo_grp:
        return demo_grp["action"].shape[0]
    for k in ("dones", "reward"):
        if k in demo_grp:
            return demo_grp[k].shape[0]
    if "obs" in demo_grp and isinstance(demo_grp["obs"], h5py.Group):
        for _, item in demo_grp["obs"].items():
            if isinstance(item, h5py.Dataset):
                return item.shape[0]
    raise RuntimeError(f"Cannot infer T for {demo_grp.name}")

def pad_or_copy_demo(src_demo: h5py.Group, dst_data_grp: h5py.Group, demo_name: str, max_len: int, compress_level=4):
    T = infer_T_from_demo(src_demo)
    # T >= max_len: copy as-is for safety (no truncation requested)
    if T >= max_len:
        # direct group copy into dst_data_grp
        src_demo.file.copy(src_demo.name, dst_data_grp, name=demo_name.split("/")[-1])
        return False, T

    # Need to pad: build a new group and write datasets according to rules
    dst_demo = dst_data_grp.create_group(demo_name.split("/")[-1])
    copy_attrs(src_demo, dst_demo)

    # First pass: copy/pad top-level datasets and groups
    for key, item in src_demo.items():
        if isinstance(item, h5py.Dataset):
            arr = item[()]  # load into memory
            zero = (key == "action")
            new_arr = pad_array(arr, max_len, zero_pad=zero)
            create_like_dataset(dst_demo, key, new_arr, like=item, compress_level=compress_level)

        elif isinstance(item, h5py.Group):
            if key == "obs":
                # create obs group and pad all datasets inside (repeat last)
                dst_obs = dst_demo.create_group("obs")
                copy_attrs(item, dst_obs)
                for subkey, subitem in item.items():
                    if isinstance(subitem, h5py.Dataset):
                        arr = subitem[()]
                        new_arr = pad_array(arr, max_len, zero_pad=False)
                        create_like_dataset(dst_obs, subkey, new_arr, like=subitem, compress_level=compress_level)
                    elif isinstance(subitem, h5py.Group):
                        # nested group under obs: recurse one level, padding all datasets
                        dst_subg = dst_obs.create_group(subkey)
                        copy_attrs(subitem, dst_subg)
                        for sk2, it2 in subitem.items():
                            if isinstance(it2, h5py.Dataset):
                                arr = it2[()]
                                new_arr = pad_array(arr, max_len, zero_pad=False)
                                create_like_dataset(dst_subg, sk2, new_arr, like=it2, compress_level=compress_level)
                            else:
                                # copy non-dataset objects as-is if any
                                item.file.copy(it2.name, dst_subg, name=sk2)
                    else:
                        # copy non-dataset objects as-is if any
                        item.file.copy(subitem.name, dst_obs, name=subkey)
            else:
                # other groups under demo: copy as-is
                src_demo.file.copy(item.name, dst_demo, name=key)
        else:
            # Unexpected object types: copy as-is
            src_demo.file.copy(item.name, dst_demo, name=key)

    return True, T

def copy_others(src_file: h5py.File, dst_file: h5py.File, skip_paths):
    # Copy all root items except those in skip_paths (e.g., 'data')
    for key, obj in src_file.items():
        root_path = f"/{key}"
        if root_path in skip_paths:
            continue
        src_file.copy(root_path, dst_file, name=key)

def process_to_dir(input_path: str, output_dir: str, max_len: int, overwrite: bool=False, compress_level: int=4):
    if not os.path.isfile(input_path):
        raise FileNotFoundError(input_path)
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, os.path.basename(input_path))
    mode = "w" if overwrite else "w-"

    with h5py.File(input_path, "r") as fin, h5py.File(out_path, mode) as fout:
        # copy root attrs
        copy_attrs(fin, fout)

        if "data" not in fin:
            # No 'data' group; whole-file copy
            copy_others(fin, fout, skip_paths=set())
            print(f"[warn] 'data' group not found; copied file as-is -> {out_path}")
            return out_path

        # Create data group
        src_data = fin["data"]
        dst_data = fout.create_group("data")
        copy_attrs(src_data, dst_data)

        # Iterate demos
        demo_keys = [k for k in src_data.keys() if k.startswith("demo_")]
        # keep stable numeric order if possible
        demo_keys.sort(key=lambda s: int(s.split("_")[1]) if "_" in s and s.split("_")[1].isdigit() else s)

        modified = 0
        for dname in demo_keys:
            changed, T = pad_or_copy_demo(src_data[dname], dst_data, dname, max_len, compress_level=compress_level)
            if changed:
                print(f"[ok] {dname}: T={T} -> {max_len} (padded; action zeros, others repeat last)")
                modified += 1
            else:
                print(f"[skip] {dname}: T={T} >= {max_len}; copied as-is")

        # Copy any non-demo content under /data
        for k, obj in src_data.items():
            if k.startswith("demo_"):
                continue
            # if not already created (e.g., we only created 'data' group), copy others
            if k not in dst_data:
                fin.copy(obj.name, dst_data, name=k)

        # Copy other root-level objects/groups outside /data
        copy_others(fin, fout, skip_paths={"/data"})

        print(f"Done. Modified {modified} demo(s). Output -> {out_path}")
        return out_path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_hdf5", type=str, default="/path/to/liulitao_data/Libero/cleaned_data_H200/libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5", help="Path to the LIBERO .hdf5 file to read")
    ap.add_argument("--output_dir", type=str, default="/path/to/liulitao_data/Libero/foam_in_libero_data/libero_spatial", help="Directory to write the processed .hdf5 (same filename)")
    ap.add_argument("--max-len", type=int, default=250, help="Target max timesteps (default: 250)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite output file if exists")
    ap.add_argument("--compress-level", type=int, default=4, choices=list(range(0,10)), help="gzip compression level (0-9)")
    args = ap.parse_args()

    try:
        process_to_dir(args.input_hdf5, args.output_dir, args.max_len, overwrite=args.overwrite, compress_level=args.compress_level)
    except FileExistsError:
        print("ERROR: Output file already exists. Use --overwrite to replace it.", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
