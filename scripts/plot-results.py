"""Render the measured result CSVs in ``results/`` to PNG charts.

Usage:
  python scripts/plot-results.py

Writes ``docs/img/spec-decode.png`` and ``docs/img/quant-quality.png``. Every
number comes from ``results/spec-bench.csv`` and ``results/quality.csv``; the
script recomputes the deltas it prints rather than hardcoding them.
"""

from __future__ import annotations

import argparse
import csv
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "img"

PROSE = "#2b6cb0"
REWRITE = "#c05621"


def read_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def spec_chart(
    rows: list[dict[str, str]],
    out: Path,
    size: tuple[float, float] = (9.5, 5.0),
) -> dict[str, dict[str, float]]:
    configs: list[str] = []
    for row in rows:
        if row["config"] not in configs:
            configs.append(row["config"])

    medians: dict[str, dict[str, float]] = {}
    for row in rows:
        medians.setdefault(row["config"], {})[row["family"]] = float(row["median"])

    short = sorted({(r["config"], r["family"], r["n"]) for r in rows if r["n"] != "7"})
    note = "".join(f"; n={n} for {cfg} {fam}" for cfg, fam, n in short)

    fig, ax = plt.subplots(figsize=size)
    height = 0.36
    base = [y for y in range(len(configs))]
    for offset, family, colour, label in (
        (-height / 2, "prose", PROSE, "prose prompts"),
        (height / 2, "rewrite", REWRITE, "rewrite prompts"),
    ):
        values = [medians[cfg][family] for cfg in configs]
        errors = [
            [
                value - float(next(r for r in rows if r["config"] == cfg and r["family"] == family)["p25"])
                for cfg, value in zip(configs, values)
            ],
            [
                float(next(r for r in rows if r["config"] == cfg and r["family"] == family)["p75"]) - value
                for cfg, value in zip(configs, values)
            ],
        ]
        ax.barh(
            [y + offset for y in base],
            values,
            height,
            xerr=errors,
            color=colour,
            label=label,
            error_kw={"elinewidth": 0.9, "capsize": 3, "ecolor": "#4a5568"},
        )
        for y, value, high in zip(base, values, errors[1]):
            ax.text(value + high + 1.0, y + offset, f"{value:.1f}", va="center", fontsize=8.5)

    ax.set_yticks(base, configs)
    ax.invert_yaxis()
    ax.set_xlabel("median decode, tokens/s (whiskers: p25 to p75)")
    ax.set_xlim(0, max(max(d.values()) for d in medians.values()) + 12)
    title = f"llama-server, --ngl 65 -c 4096, rented RTX 4080 SUPER, n=7 distinct prompts per cell{note}"
    ax.set_title(
        textwrap.fill(title, width=int(size[0] * 9)),
        fontsize=9.5,
        loc="left",
    )
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return medians


def quality_chart(rows: list[dict[str, str]], out: Path) -> None:
    published = [r for r in rows if r["name"].startswith("REF-")]
    ours = [r for r in rows if not r["name"].startswith("REF-")]

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    for group, colour, marker, label in (
        (ours, "#2b6cb0", "o", "measured here"),
        (published, "#276749", "D", "published reference"),
    ):
        ax.scatter(
            [float(r["gib"]) for r in group],
            [float(r["ppl"]) for r in group],
            s=[40 + 320 * float(r["mean_kld"]) for r in group],
            c=colour,
            marker=marker,
            alpha=0.75,
            label=label,
            edgecolors="white",
            linewidths=0.8,
        )

    offsets = {
        "stock-IQ1_S": (10, -24),
        "stock-IQ1_M": (10, -4),
        "gdn-IQ1_S": (10, -4),
        "gdnC-IQ2": (8, 50),
        "gdn-IQ1_M": (10, 10),
        "REF-IQ2_XXS": (12, -12),
        "REF-unsloth-UD-IQ2_XXS": (10, -4),
    }
    for row in rows:
        dx, dy = offsets.get(row["name"], (10, -4))
        ax.annotate(
            f"{row['name']}\n{float(row['gib']):.2f} GiB, PPL {float(row['ppl']):.4f}, KLD {float(row['mean_kld']):.3f}",
            (float(row["gib"]), float(row["ppl"])),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.5,
            ha="right" if dx < 0 else "left",
            arrowprops={"arrowstyle": "-", "color": "#a0aec0", "linewidth": 0.7} if dy > 20 else None,
        )

    ax.set_xlabel("file size, GiB")
    ax.set_ylabel("wikitext-2 test perplexity")
    ax.set_title(
        "Marker area scales with mean KL divergence against the Q8_0 reference (PPL 6.7500); lower left is better",
        fontsize=9.5,
        loc="left",
    )
    ax.set_ylim(7.1, 16.2)
    ax.set_xlim(6.3, 10.4)
    ax.grid(color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec-size",
        nargs=2,
        type=float,
        default=(9.5, 5.0),
        metavar=("W", "H"),
        help="figure size in inches for the speculative-decoding chart",
    )
    args = parser.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    spec = spec_chart(read_csv("spec-bench.csv"), OUT / "spec-decode.png", tuple(args.spec_size))
    quality_chart(read_csv("quality.csv"), OUT / "quant-quality.png")

    baseline = spec["none"]
    for family in ("prose", "rewrite"):
        value = spec["draft-mtp"][family]
        delta = (value - baseline[family]) / baseline[family] * 100
        print(f"draft-mtp vs none on {family}: {baseline[family]:.2f} -> {value:.2f} t/s ({delta:+.0f}%)")
    print(f"wrote {OUT / 'spec-decode.png'} and {OUT / 'quant-quality.png'}")


if __name__ == "__main__":
    main()
