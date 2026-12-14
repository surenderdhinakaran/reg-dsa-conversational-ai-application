import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.graph import build_graph
from app.history import SQLHistoryStore
from app.utils import resolve_path_within


def main() -> None:
    parser = argparse.ArgumentParser(description="Print LangGraph flow as Mermaid.")
    parser.add_argument("--out", help="Optional output file path for Mermaid text.")
    parser.add_argument("--png", help="Optional output file path for a PNG image.")
    args = parser.parse_args()

    graph = build_graph(settings, SQLHistoryStore(), enable_vector_store=False)
    if not hasattr(graph, "get_graph"):
        raise RuntimeError("LangGraph does not expose get_graph() on this version.")

    drawable = graph.get_graph()
    if args.png:
        png_path = resolve_path_within(ROOT, args.png)
        try:
            drawable.draw_mermaid_png(output_file_path=str(png_path))
            print(f"Wrote PNG flow to {png_path}")
        except Exception as exc:
            raise RuntimeError(f"Failed to render PNG: {exc}") from exc

    mermaid = drawable.draw_mermaid()
    if args.out:
        out_path = resolve_path_within(ROOT, args.out)
        out_path.write_text(mermaid, encoding="utf-8")
        print(f"Wrote Mermaid flow to {out_path}")
    if not args.out and not args.png:
        print(mermaid)


if __name__ == "__main__":
    main()
