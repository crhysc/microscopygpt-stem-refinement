"""One table of the test MAE on lattice parameter a per checkpoint, from the fresh inference jobs of watch_checkpoints.sh.

Usage: python collect_scores.py [RUN_NAME]     (default mixed_v2)
Reads data/runs/strategy_a/RUN_NAME_step_N/scores.json. The columns are the stages of the loop: the greedy first
proposals, the answers after the choice among the first proposals, and the answers after each correction.
"""
import json
import sys
from pathlib import Path

P = Path(__file__).resolve().parents[3]
name = sys.argv[1] if len(sys.argv) > 1 else "mixed_v2"
rows = []
for folder in (P / "data/runs/strategy_a").glob(f"{name}_step_*"):
    scores = folder / "scores.json"
    if scores.exists():
        rows.append((int(folder.name.split("_step_")[1]), json.loads(scores.read_text())))
print(f"{'step':>6}  " + "  ".join(f"{s:>12}" for s in ("first", "chosen", "correction 1", "correction 2")) + "   within 0.01 at the end")
for step, scores in sorted(rows):
    by_stage = {str(s["round"]): s for s in scores}
    cells = [f"{by_stage[k]['a']:12.4f}" if k in by_stage else f"{'running':>12}" for k in ("0", "chosen", "1", "2")]
    print(f"{step:6d}  " + "  ".join(cells) + f"   {scores[-1]['a_within_0.01']:.3f}")
