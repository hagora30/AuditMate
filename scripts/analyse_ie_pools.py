import csv
import re
from pathlib import Path

from huggingface_hub import hf_hub_download

from auditmate.text_norm import normalise_text

REPO = "abdoelsayed/CORU"
ROOT = Path("data/raw/coru")
NUMBERS = re.compile(r"[0-9\u0660-\u0669.,/]+")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def name_key(name: str) -> str:
    return normalise_text(name).casefold()


def stripped_key(name: str) -> str:
    return " ".join(NUMBERS.sub(" ", name_key(name)).split())


def share(part: int, whole: int) -> str:
    return f"{part} of {whole} ({100 * part / whole:.1f}%)" if whole else "0 of 0"


def main() -> None:
    train_path = Path(hf_hub_download(REPO, "IE/train.csv", repo_type="dataset", local_dir=ROOT))
    train = read_rows(train_path)
    test = read_rows(ROOT / "IE/test.csv")
    lines = [f"rows: train={len(train)}, test={len(test)}"]

    train_exact = {name_key(r["Item_Name"]) for r in train}
    train_stripped = {stripped_key(r["Item_Name"]) for r in train}
    exact = sum(name_key(r["Item_Name"]) in train_exact for r in test)
    stripped = sum(stripped_key(r["Item_Name"]) in train_stripped for r in test)
    lines.append(f"test names identical to a train name: {share(exact, len(test))}")
    lines.append(f"test names identical after removing numbers: {share(stripped, len(test))}")
    lines.append(
        f"test rows with no train match even after removing numbers (strict held-out): "
        f"{len(test) - stripped}"
    )
    for label, rows in (("train", train), ("test", test)):
        keys = [name_key(r["Item_Name"]) for r in rows]
        lines.append(f"duplicate names inside {label}: {len(keys) - len(set(keys))}")

    train_brands = {name_key(r["Brand"]) for r in train if r["Brand"].strip()}
    test_brands = {name_key(r["Brand"]) for r in test if r["Brand"].strip()}
    shared_brands = len(test_brands & train_brands)
    lines.append(f"distinct test brands also in train: {share(shared_brands, len(test_brands))}")
    strict = [r for r in test if stripped_key(r["Item_Name"]) not in train_stripped]
    unique_strict = {stripped_key(r["Item_Name"]) for r in strict}
    brand_free = [
        r for r in strict if not r["Brand"].strip() or name_key(r["Brand"]) not in train_brands
    ]
    lines.append(f"strict held-out rows: {len(strict)}; unique names: {len(unique_strict)}")
    lines.append(f"strict rows with a brand absent from train (or no brand): {len(brand_free)}")
    train_tokens = {t for r in train for t in name_key(r["Item_Name"]).split()}
    test_token_list = [t for r in test for t in name_key(r["Item_Name"]).split()]
    test_types = set(test_token_list)
    lines.append(
        f"test token types seen in train: {share(len(test_types & train_tokens), len(test_types))}"
    )
    lines.append(
        "test token occurrences seen in train: "
        f"{share(sum(t in train_tokens for t in test_token_list), len(test_token_list))}"
    )

    train_classes = {r["class"] for r in train}
    test_classes = {r["class"] for r in test}
    lines.append(f"classes: train={len(train_classes)}, test={len(test_classes)}")
    lines.append(f"classes only in test: {sorted(test_classes - train_classes)}")

    report = ROOT / "ie_overlap.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("report written to", report)


if __name__ == "__main__":
    main()
