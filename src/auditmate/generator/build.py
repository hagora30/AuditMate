from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from auditmate.generator.dataset import BuildReport, build_dataset
from auditmate.generator.pools import Pools, load_pools
from auditmate.generator.render import Renderer
from auditmate.generator.sampler import SamplerConfig
from auditmate.generator.templates import templates_for

FONT_STYLES = ("Regular", "Bold")  # the faces the generated CSS declares


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m auditmate.generator.build",
        description="Build a dataset split with the real browser.",
    )
    parser.add_argument("--split", choices=("dev", "heldout"), default="dev")
    parser.add_argument("--count", type=_positive, default=20, help="transactions to build")
    parser.add_argument("--seed", type=int, default=2026, help="master seed")
    parser.add_argument("--start-index", type=_non_negative, default=0)
    parser.add_argument(
        "--long-share",
        type=_share,
        default=0.15,
        help="share of transactions with long item lists, which give multi-page documents",
    )
    parser.add_argument("--out", type=Path, default=Path("data/dataset"))
    parser.add_argument("--fonts", type=Path, default=Path("assets/fonts"))
    parser.add_argument(
        "--ie-dir",
        type=Path,
        default=Path("data/pools"),
        help="folder with ie_dev.json / ie_heldout.json; grocery items are skipped if absent",
    )
    parser.add_argument("--allow-rejections", action="store_true")
    parser.add_argument(
        "--discrepancy-share",
        type=_share,
        default=0.4,
        help="transaction share receiving post-sampling reconciliation discrepancies",
    )
    return parser.parse_args(argv)


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _share(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def _non_negative(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def resolve_ie_dir(ie_dir: Path | None, split: str) -> Path | None:
    """The IE pool folder if it holds this split's file, otherwise None."""
    if ie_dir is not None and (Path(ie_dir) / f"ie_{split}.json").is_file():
        return Path(ie_dir)
    return None


def missing_fonts(fonts_dir: Path, split: str) -> list[Path]:
    """Font files the templates of ``split`` need (``<family>/<family>-<style>.ttf``)."""
    families = sorted({template.font for template in templates_for(split)})
    needed = [Path(fonts_dir) / f / f"{f}-{style}.ttf" for f in families for style in FONT_STYLES]
    return [path for path in needed if not path.is_file()]


def console_safe(text: str) -> str:
    """ASCII-only text: Windows consoles may not encode Arabic and would raise."""
    return text.encode("ascii", "backslashreplace").decode("ascii")


def format_report(report: BuildReport, out_dir: Path) -> list[str]:
    total = len(report.accepted) + len(report.rejected)
    lines = [f"split {report.split}: {len(report.accepted)} of {total} transactions accepted"]
    subsets: dict[str, int] = {}
    for transaction in report.accepted:
        subsets[transaction.subset] = subsets.get(transaction.subset, 0) + 1
    if subsets:
        lines.append("subsets: " + ", ".join(f"{k}={v}" for k, v in sorted(subsets.items())))
    if report.degradation_summary is not None:
        summary = report.degradation_summary
        lines.append(
            "transaction rejection rate: "
            f"{summary['transactions_rejected']}/{summary['transactions_requested']} "
            f"({summary['transaction_rejection_rate']:.2%})"
        )
        for level, stats in summary["by_level"].items():
            if stats["documents_assigned"]:
                lines.append(
                    f"degradation {level}: transactions rejected "
                    f"{stats['transactions_rejected']}/{stats['transactions_assigned']}; "
                    f"documents accepted {stats['documents_accepted']}/"
                    f"{stats['documents_assigned']}; pages accepted {stats['pages_accepted']}"
                    f"; pages in rejected transactions attempted "
                    f"{stats['pages_attempted_in_rejected_transactions']}"
                )
    injection = report.discrepancy_summary
    if injection is not None:
        counts = ", ".join(
            f"{kind}={number}" for kind, number in injection["counts_by_type"].items() if number
        )
        lines.append(
            f"discrepancies: {injection['injected_transactions']} transactions; "
            f"share={injection['share']:.2%}" + (f"; {counts}" if counts else "")
        )
    for rejection in report.rejected:
        lines.append(f"REJECTED {rejection.transaction_id} at gate {rejection.gate}")
        lines.extend(f"    {console_safe(reason)}" for reason in rejection.reasons)
    for issue in report.separation_issues:
        lines.append(
            f"SEPARATION {issue.code} {console_safe(issue.path)} {console_safe(issue.message)}"
        )
    lines.append(f"output: {out_dir}")
    return lines


def main(
    argv: Sequence[str] | None = None,
    *,
    renderer_factory: Callable[[], Any] = Renderer,
) -> int:
    args = parse_args(argv)
    missing = missing_fonts(args.fonts, args.split)
    if missing:
        print(f"missing font files under {args.fonts}:")
        for path in missing:
            print(f"    {path}")
        return 2

    ie_dir = resolve_ie_dir(args.ie_dir, args.split)
    if ie_dir is None:
        print(f"note: no ie_{args.split}.json in {args.ie_dir}; grocery items are not used")
    pools: Pools = load_pools(args.split, ie_dir)
    config = SamplerConfig(master_seed=args.seed, long_document_probability=args.long_share)
    with renderer_factory() as renderer:
        report = build_dataset(
            config,
            pools,
            renderer=renderer,
            out_dir=args.out,
            fonts_dir=args.fonts,
            browser_version=renderer.browser_version,
            count=args.count,
            start_index=args.start_index,
            discrepancy_share=args.discrepancy_share,
        )

    print("\n".join(format_report(report, args.out)))
    failed = bool(report.separation_issues) or (bool(report.rejected) and not args.allow_rejections)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
