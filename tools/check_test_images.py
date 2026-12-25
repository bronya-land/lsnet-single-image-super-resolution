from pathlib import Path

from PIL import Image

ROOT = Path(r"D:\intelligence_system\ClassDesign")
OUT = ROOT / "test_images"


def main() -> None:
    lr_files = sorted((OUT / "LR").glob("*.png"))
    hr_files = sorted((OUT / "HR").glob("*.png"))
    assert len(lr_files) == 12, len(lr_files)
    assert len(hr_files) == 12, len(hr_files)
    assert [p.name for p in lr_files] == [p.name for p in hr_files]
    total_lr = 0
    for lr_path in lr_files:
        hr_path = OUT / "HR" / lr_path.name
        with Image.open(lr_path) as lr, Image.open(hr_path) as hr:
            assert hr.size == (lr.width * 4, lr.height * 4), (lr_path, lr.size, hr.size)
            total_lr += lr_path.stat().st_size
            print(f"{lr_path.stem:16s} LR={lr.width:4d}x{lr.height:<4d} HR={hr.width:4d}x{hr.height:<4d}")
    print(f"OK: 12 pairs, LR bytes={total_lr}, HR bytes={sum(p.stat().st_size for p in hr_files)}")


if __name__ == "__main__":
    main()
