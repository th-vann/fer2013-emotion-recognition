import shutil
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "data" / "fer2013"


def main():
    if (DEST / "train").exists() and (DEST / "test").exists():
        print(f"Dataset already present at {DEST}")
        return
    import kagglehub  

    src = Path(kagglehub.dataset_download("msambare/fer2013"))
    #kagglehub returns the folder contains train/ and test

    candidates = [p for p in [src, *src.rglob("*")] if (p / "train").is_dir() and (p / "test").is_dir()]
    if not candidates:

        raise RuntimeError(f"Could not find train/ and test/ folders under {src}")
    root = candidates[0]

    DEST.mkdir(parents=True, exist_ok=True)
    
    for split in ("train", "test"):
        shutil.copytree(root / split, DEST / split, dirs_exist_ok=True)
    print(f"Dataset copied to {DEST}")


if __name__ == "__main__":
    main()
