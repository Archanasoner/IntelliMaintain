"""
Downloads the 40 original recordings this project uses from the Case Western Reserve
University Bearing Data Center into data/raw/ (about 250 MB).

Run from the repository root:  python -m ml.download_cwru
Source: https://engineering.case.edu/bearingdatacenter
"""
from rag.download_manuals import fetch
from ml.load_data import FILE_INFO, RAW_DIR, load_signal

URL = "https://engineering.case.edu/sites/default/files/{}.mat"


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    bad = []
    for n, file_no in enumerate(sorted(FILE_INFO), 1):
        path = RAW_DIR / f"{file_no}.mat"
        label, size, load = FILE_INFO[file_no]
        try:
            if not path.exists():
                path.write_bytes(fetch(URL.format(file_no), magic=b"MATLAB"))
            samples = len(load_signal(path, file_no))
            print(f"[{n:2d}/{len(FILE_INFO)}] {path.name}  {label}, 0.{size:03d} in, {load} HP, {samples} samples")
        except Exception as e:
            bad.append(file_no)
            print(f"[{n:2d}/{len(FILE_INFO)}] {path.name}  FAILED: {e}")
    if bad:
        raise SystemExit(f"\n{len(bad)} files failed: {bad}. Run this again, or download them in a browser from "
                         f"{URL.format('<number>')} into {RAW_DIR}. Delete any damaged file first.")
    print("\nAll recordings present. Next: python -m eval.run_ablation")


if __name__ == "__main__":
    main()
