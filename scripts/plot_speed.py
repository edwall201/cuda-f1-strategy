"""Draws the README's chart of the engines, docs/speed_light.svg and docs/speed_dark.svg, and prints the numbers.

Usage: python scripts/plot_speed.py

Reads results/speed.csv, which scripts/time_engines.ps1 makes: f1_bench with every engine in turn, in several processes.
A bar is the middle one of the medians of the processes. Needs only the standard library.
"""
import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINES = [
    ("cpu_omp", "the rules as written, on 8 threads"),
    ("cpu_avx2", "vectors of 8 plans"),
    ("cpu_avx512", "vectors of 16 plans"),
    ("gpu_v0", "one thread per race"),
    ("gpu_v1", "small cars, one pass per lap"),
    ("gpu_v2", "running order in registers"),
    ("gpu_v3", "tables in shared memory"),
    ("gpu_v4", "a warp runs one race under 32 plans"),
    ("gpu_v5", "less arithmetic, less shared memory"),
    ("gpu_v6", "the laps before a stop only once"),
]
THEMES = {
    "light": {"ink": "#191919", "sub": "#666666", "axis": "#c2c2c2", "gpu": "#257de0", "cpu": "#8f8f8f"},
    "dark": {"ink": "#efefef", "sub": "#9c9c9c", "axis": "#474747", "gpu": "#338ced", "cpu": "#7a7a7a"},
}
WIDTH, LEFT, RIGHT, TOP, PITCH, BAR, RADIUS = 760, 322, 700, 44, 30, 20, 4


def speeds():
    """Million races per second: for each engine, the median of every process."""
    rounds = {}
    with open(ROOT / "results" / "speed.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            races = int(row["plans"]) * int(row["races_per_plan"])
            processes = rounds.setdefault(row["engine"], [])
            if int(row["round"]) == 0:  # another process
                processes.append([])
            processes[-1].append(races / float(row["ms"]) / 1000)
    return {engine: [statistics.median(p) for p in processes] for engine, processes in rounds.items()}


def draw(speed, theme):
    height = TOP + PITCH * len(ENGINES) + 4
    scale = (RIGHT - LEFT) / max(speed.values())
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" '
        f'font-family="-apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif" font-size="13">',
        f'<text x="0" y="18" font-size="15" font-weight="600" fill="{theme["ink"]}">Million races per second</text>',
    ]
    for i, (engine, change) in enumerate(ENGINES):
        y = TOP + PITCH * i
        base = y + BAR / 2 + 4.5
        w = max(speed[engine] * scale, 1.5)
        r = min(RADIUS, w / 2)
        out.append(f'<text x="0" y="{base}" font-weight="600" fill="{theme["ink"]}">{engine}</text>')
        out.append(f'<text x="86" y="{base}" fill="{theme["sub"]}">{change}</text>')
        out.append(f'<path d="M{LEFT},{y} h{w - r:.1f} a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f} v{BAR - 2 * r:.1f} '
                   f'a{r:.1f},{r:.1f} 0 0 1 -{r:.1f},{r:.1f} h-{w - r:.1f} z" fill="{theme[engine[:3]]}"/>')
        out.append(f'<text x="{LEFT + w + 8:.1f}" y="{base}" font-weight="600" fill="{theme["ink"]}">'
                   f'{speed[engine]:.{1 if speed[engine] >= 1 else 2}f}</text>')
    out.append(f'<path d="M{LEFT},{TOP - 5} V{height - 5}" stroke="{theme["axis"]}"/>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    medians = speeds()
    for engine, values in medians.items():
        print(f"{engine:10}  {statistics.median(values):8.3f}   of {', '.join(f'{v:.3f}' for v in values)}")
    middle = {engine: statistics.median(values) for engine, values in medians.items()}
    for name, theme in THEMES.items():
        path = ROOT / "docs" / f"speed_{name}.svg"
        path.write_text(draw(middle, theme), encoding="utf-8", newline="\n")
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
