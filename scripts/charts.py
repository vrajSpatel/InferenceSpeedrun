from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from app.config import STAGES

BENCH_DIR = Path("results/bench")
CHART_FILE = Path("results/speed.png")
NAMES = {
    "baseline": "0 Baseline",
    "torch-tuned": "1 Tuned PyTorch",
    "onnx": "2 ONNX Runtime",
    "onnx-int8": "3 INT8",
    "batching": "4 Batching",
    "cache": "5 Cache, no repeats",
    "parallel": "6 Parallel workers",
}
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def load_results(suffix: str = "", folder: Path = BENCH_DIR) -> pd.DataFrame:
    files = [folder / f"{stage}{suffix}_summary.csv" for stage in STAGES]
    results = pd.concat([pd.read_csv(file) for file in files if file.exists()])
    results["name"] = results["stage"].map(NAMES)
    return results.reset_index(drop=True)


def style(figure: go.Figure, title: str, height: int) -> go.Figure:
    figure.update_layout(
        title={"text": title, "x": 0.01, "font": {"size": 20, "color": TEXT}},
        font={"family": "Segoe UI, Arial, sans-serif", "size": 13, "color": MUTED},
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=height,
        margin={"l": 20, "r": 40, "t": 90, "b": 50},
    )
    return figure


def spread(rows: pd.DataFrame, metric: str) -> dict:
    return {
        "type": "data",
        "symmetric": False,
        "array": rows[f"{metric}_max"] - rows[metric],
        "arrayminus": rows[metric] - rows[f"{metric}_min"],
        "color": MUTED,
        "thickness": 1.2,
        "width": 4,
    }


def speed_chart(results: pd.DataFrame, users: int = 32) -> go.Figure:
    rows = results[results["users"] == users]
    figure = make_subplots(
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.08,
        subplot_titles=[
            "Requests answered per second (higher is better)",
            "p95 wait in milliseconds (lower is better)",
        ],
    )
    for column, metric in enumerate(["throughput_rps", "p95_ms"], start=1):
        figure.add_bar(
            x=rows[metric],
            y=rows["name"],
            orientation="h",
            width=0.5,
            marker={"color": BLUE, "cornerradius": 4},
            error_x=spread(rows, metric),
            showlegend=False,
            hovertemplate="%{y}: %{x:,.0f}<extra></extra>",
            row=1,
            col=column,
        )
        limit = rows[f"{metric}_max"].max()
        for row in rows.itertuples():
            figure.add_annotation(
                x=getattr(row, f"{metric}_max") + limit * 0.02,
                y=row.name,
                text=f"<b>{getattr(row, metric):,.0f}</b>",
                showarrow=False,
                xanchor="left",
                font={"color": TEXT},
                row=1,
                col=column,
            )
        figure.update_xaxes(
            range=[0, limit * 1.15], showgrid=False, showticklabels=False, row=1, col=column
        )
    figure.update_yaxes(autorange="reversed", tickfont={"color": TEXT}, ticksuffix="  ")
    return style(figure, f"Speed at each stage with {users} people using it at once", 440)


def throughput_by_users(results: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    colors = {"baseline": BLUE, "onnx": ORANGE, "onnx-int8": AQUA, "parallel": YELLOW}
    for stage, color in colors.items():
        rows = results[results["stage"] == stage]
        figure.add_scatter(
            x=rows["users"].astype(str),
            y=rows["throughput_rps"],
            name=NAMES[stage],
            mode="lines+markers+text",
            text=[""] * (len(rows) - 1) + [f"  {NAMES[stage]}"],
            textposition="middle right",
            textfont={"color": TEXT},
            line={"color": color, "width": 2},
            marker={"size": 8},
            cliponaxis=False,
        )
    figure.update_xaxes(title="People using it at once", type="category")
    figure.update_yaxes(title="Requests per second", rangemode="tozero", gridcolor=GRID)
    style(figure, "Throughput as more people use it", 440)
    return figure.update_layout(margin_r=170, hovermode="x unified", showlegend=False)


def main():
    figure = speed_chart(load_results())
    figure.write_image(CHART_FILE, width=1100, height=440, scale=2)
    print(f"Saved {CHART_FILE}")


if __name__ == "__main__":
    main()
