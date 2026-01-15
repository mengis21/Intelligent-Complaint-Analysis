import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src import config, eda, preprocessing


def run(input_path: Path, output_path: Path) -> None:
    """Task 1: EDA + preprocessing.

    - Loads the full CFPB dataset
    - Filters to the in-scope product categories
    - Drops empty narratives and applies light text cleaning
    - Saves `data/filtered_complaints.csv`
    - Saves EDA plots into `reports/images/`
    """

    df_raw = preprocessing.load_raw_complaints(path=str(input_path))

    # Raw narrative coverage (before filtering / cleaning)
    raw_has_narrative = df_raw["narrative"].fillna("").astype(str).str.strip().ne("")
    raw_total = len(df_raw)
    raw_with = int(raw_has_narrative.sum())
    raw_without = int((~raw_has_narrative).sum())

    df_filtered = preprocessing.prepare_complaints(df_raw)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_filtered.to_csv(output_path, index=False)

    stats = eda.compute_summary_stats(df_filtered)
    eda.write_summary_markdown(stats, config.TASK1_REPORT_PATH)

    # Plots requested by the spec
    eda.plot_top_categories(df_filtered, "product_category", config.REPORTS_IMAGES_DIR / "product_distribution.png", top_n=10)
    eda.plot_narrative_length_distribution(
        df_filtered,
        config.REPORTS_IMAGES_DIR / "narrative_word_count.png",
        title="Consumer Complaint Narrative Length (Word Count)",
    )
    eda.plot_monthly_trend(df_filtered, config.REPORTS_IMAGES_DIR / "monthly_trend.png")

    # Add a short inline summary to the console for convenience
    print(f"Raw rows: {raw_total:,}")
    print(f"Raw with narratives: {raw_with:,} | without: {raw_without:,}")
    print(f"Filtered rows (in-scope + cleaned): {len(df_filtered):,}")
    print(f"Saved filtered dataset to {output_path}")
    print(f"Task 1 summary written to {config.TASK1_REPORT_PATH}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare CFPB complaints for RAG pipeline")
    parser.add_argument(
        "--input",
        type=Path,
        default=config.RAW_DATA_PATH,
        help="Path to raw complaints CSV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.FILTERED_DATA_PATH,
        help="Path to write filtered & cleaned dataset",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.input, args.output)
