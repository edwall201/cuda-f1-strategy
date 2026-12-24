"""Draws the roofline of the GPU engines, docs/roofline_light.svg and docs/roofline_dark.svg, and prints the numbers.

Usage: python scripts/plot_roofline.py

A dot is an engine: how many instructions it runs per second, and how many of them for each byte that it moves to or from
DRAM. The line is the most that this GPU can do. What an engine does for a race comes from results/ncu.csv
(scripts/profile.ps1), its speed from results/speed.csv and the limits from results/ceilings.csv (scripts/time_engines.ps1).
Needs only the standard library.
"""
import csv
import math
import statistics

from plot_speed import ROOT, THEMES, speeds

# The engines, and where their labels stand: distance from the dot, and which end of the text is there.
LABELS = {
    "gpu_v0": (10, 15, "start"),
    "gpu_v1": (10, 15, "start"),
    "gpu_v2": (10, 15, "start"),
    "gpu_v3": (10, 15, "start"),
    "gpu_warp": (-13, 4.5, "end"),
    "gpu_v4": (0, 24, "middle"),
    "gpu_v5": (0, 24, "middle"),
}
SURFACE = {"light": "#ffffff", "dark": "#0d1117"}
WIDTH, HEIGHT, LEFT, RIGHT, TOP, BOTTOM = 760, 420, 34, 572, 72, 372
X_FROM, X_TO, Y_FROM, Y_TO = 0.3, 1000, 0.1, 10
NO_DRAM = {"gpu_v4": 630, "gpu_v5": 718}  # these use next to none, and stand to the right of the axis
GAP = 14  # between the axis and the place for these


def rows(name):
    with open(ROOT / "results" / name, encoding="ascii") as f:
        return list(csv.DictReader(f))


def limits():
    """What the GPU can do at most, 1e9 per second: the median of the processes."""
    values = {}
    for row in rows("ceilings.csv"):
        values.setdefault(row["ceiling"], []).append(float(row["billion_per_second"]))
    return {ceiling: statistics.median(v) for ceiling, v in values.items()}


def engines():
    """For each engine: instructions per race, how busy the unit for loads and stores is, and what the limits are about,
    in 1e9 per second."""
    speed = {engine: statistics.median(processes) for engine, processes in speeds().items()}
    result = {}
    for row in rows("ncu.csv"):
        engine = row["engine"]
        # A lane is a race under one plan, but in gpu_warp a race takes a whole warp.
        races = int(row["threads"]) / (32 if engine == "gpu_warp" else 1)
        per_second = speed[engine] * 1e6 / races
        result[engine] = {
            "per_race": float(row["lane_instructions_m"]) * 1e6 / races,
            "instructions": float(row["lane_instructions_m"]) * 1e6 * per_second / 1e9,
            "loads_pct": float(row["lsu_pct"]),
            "l2": float(row["l2_gb"]) * per_second,
            "dram": float(row["dram_gb"]) * per_second,
        }
    return result


def x_of(intensity):
    return LEFT + (RIGHT - LEFT) * math.log(intensity / X_FROM) / math.log(X_TO / X_FROM)


def y_of(instructions):
    return BOTTOM - (BOTTOM - TOP) * math.log(instructions / 1000 / Y_FROM) / math.log(Y_TO / Y_FROM)


def draw(engine, limit, theme, surface):
    text = f'fill="{theme["sub"]}"'
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" '
        f'font-family="-apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif" font-size="13">',
        f'<text x="0" y="18" font-size="15" font-weight="600" fill="{theme["ink"]}">'
        f'Trillion instructions per second, counted for each lane</text>',
        f'<text x="0" y="39" {text}>The line is the most that this GPU can do, the percentage how much of that an engine '
        f'reaches.</text>',
    ]
    for value in (0.1, 0.3, 1, 3, 10):
        y = y_of(value * 1000)
        out.append(f'<path d="M{LEFT},{y:.1f} H{RIGHT} M{RIGHT + GAP},{y:.1f} H{WIDTH}" stroke="{theme["axis"]}" '
                   f'stroke-opacity="{1 if value == Y_FROM else 0.35}"/>')
        out.append(f'<text x="{LEFT - 8}" y="{y + 4.5:.1f}" text-anchor="end" {text}>{value:g}</text>')
    for value in (1, 10, 100, 1000):
        x = x_of(value)
        out.append(f'<path d="M{x:.1f},{BOTTOM} v5" stroke="{theme["axis"]}"/>')
        out.append(f'<text x="{x:.1f}" y="{BOTTOM + 20}" text-anchor="middle" {text}>{value:,}</text>')
    out.append(f'<text x="{(LEFT + RIGHT) / 2}" y="{BOTTOM + 42}" text-anchor="middle" {text}>'
               f'Instructions per byte read from DRAM or written to it</text>')
    out.append(f'<text x="{sum(NO_DRAM.values()) / 2}" y="{BOTTOM + 20}" text-anchor="middle" {text}>next to no DRAM</text>')

    top, knee = limit["instructions"], limit["instructions"] / limit["dram"]
    out.append(f'<path d="M{LEFT},{y_of(X_FROM * limit["dram"]):.1f} L{x_of(knee):.1f},{y_of(top):.1f} H{RIGHT} '
               f'M{RIGHT + GAP},{y_of(top):.1f} H{WIDTH}" fill="none" stroke="{theme["ink"]}" stroke-width="2"/>')
    out.append(f'<text x="{x_of(knee) + 6:.1f}" y="{y_of(top) - 9:.1f}" {text}>'
               f'Adds and multiply-adds, within 85 W: {top / 1000:.1f}</text>')
    slope = math.degrees(math.atan2(y_of(1000) - y_of(100), x_of(1000 / limit["dram"]) - x_of(100 / limit["dram"])))
    x, y = x_of(1.7), y_of(1.7 * limit["dram"])
    out.append(f'<text transform="translate({x:.1f},{y:.1f}) rotate({slope:.1f})" y="-9" text-anchor="middle" {text}>'
               f'DRAM: {limit["dram"]:.0f} GB/s</text>')

    dots = {}
    for name in LABELS:
        e = engine[name]
        intensity = e["instructions"] / e["dram"] if e["dram"] else math.inf
        dots[name] = (NO_DRAM[name] if name in NO_DRAM else x_of(intensity), y_of(e["instructions"]),
                      e["instructions"] / min(top, intensity * limit["dram"]))
    for name, (x, y, share) in dots.items():
        if any(abs(x - other) < 8 and above < y for other, above, _ in dots.values()):
            continue  # the line of the dot above is enough
        roof = y_of(engine[name]["instructions"] / share)
        out.append(f'<path d="M{x:.1f},{y:.1f} V{roof:.1f}" stroke="{theme["sub"]}" stroke-dasharray="1.5 3.5"/>')
    order = [dots[name][:2] for name in sorted(LABELS) if name != "gpu_warp"]
    out.append(f'<path d="M{" L".join(f"{x:.1f},{y:.1f}" for x, y in order)}" fill="none" stroke="{theme["gpu"]}" '
               f'stroke-width="1.5" stroke-opacity="0.6"/>')
    for name, (x, y, share) in dots.items():
        fill, stroke = (surface, theme["gpu"]) if name == "gpu_warp" else (theme["gpu"], surface)
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        dx, dy, anchor = LABELS[name]
        out.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" {text}><tspan font-weight="600" '
                   f'fill="{theme["ink"]}">{name}</tspan> {100 * share:.0f}%</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    limit, engine = limits(), engines()
    print("How much of each limit an engine reaches")
    print("engine    a race takes    1e12/s   instructions   loads, stores       L2     DRAM")
    for name in LABELS:
        e = engine[name]
        share = {ceiling: 100 * e[ceiling] / value for ceiling, value in limit.items()}
        print(f"{name:10}{e['per_race']:12,.0f}{e['instructions'] / 1000:10.2f}{share['instructions']:14.0f}%"
              f"{e['loads_pct']:15.0f}%{share['l2']:8.0f}%{share['dram']:8.0f}%")
    print("The limits: " + ", ".join(f"{ceiling} {value:,.0f}e9/s" for ceiling, value in limit.items()))
    for theme, colors in THEMES.items():
        path = ROOT / "docs" / f"roofline_{theme}.svg"
        path.write_text(draw(engine, limit, colors, SURFACE[theme]), encoding="utf-8", newline="\n")
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
