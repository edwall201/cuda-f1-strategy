"""Draws which laps gpu_v6 simulates for the default question, docs/plans_light.svg and docs/plans_dark.svg.

Usage: python scripts/plot_plans.py

The picture follows from the plans alone, one for a stop on each lap to come, and from the way that src/plan_order.h puts
them into groups. It shows a race in which no safety car brings a stop forward. Needs only the standard library.
"""
from plot_speed import ROOT, THEMES

FIRST, LAST, FINISH = 18, 65, 66  # laps: of the first and the last stop, and the end of the race
LANES = 16
WIDTH, LEFT, RIGHT, TOP, ROW, GAP = 760, 150, 752, 58, 5, 12
# Of the same blue: before the stop, and from the stop on.
BLUES = {"light": ("#a9ccf4", "#257de0"), "dark": ("#24507f", "#338ced")}


def groups():
    """The laps of the stops, as in plan_order.h: the first group also has the plan that stops last."""
    stops = [FIRST, LAST, *range(FIRST + 1, LAST)]
    parts = [stops[i:i + LANES] for i in range(0, len(stops), LANES)]
    return [[*parts[0][:1], *parts[0][2:], LAST], *parts[1:]]


def x_of(lap):
    """Where this lap begins."""
    return LEFT + (RIGHT - LEFT) * (lap - FIRST) / (FINISH + 1 - FIRST)


def draw(theme, blues):
    before, after = blues
    text = f'fill="{theme["sub"]}"'
    parts = groups()
    height = TOP + len(parts) * (LANES * ROW + GAP) + 32
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" '
        f'font-family="-apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif" font-size="13">',
        f'<text x="0" y="18" font-size="15" font-weight="600" fill="{theme["ink"]}">The laps that v6 simulates, for '
        f'{sum(map(len, parts))} plans</text>',
        f'<text x="0" y="39" {text}>A row is a plan. Its color changes where the car stops.</text>',
    ]
    y = TOP
    saved = 0  # the row under which the race is saved
    arrows = []
    for number, stops in enumerate(parts):
        start = FIRST if number == 0 else stops[0]
        for i, stop in enumerate(stops):
            top = y + i * ROW
            out.append(f'<path d="M{x_of(start):.1f},{top} H{x_of(stop):.1f} v{ROW - 1} H{x_of(start):.1f} z" fill="{before}"/>'
                       f'<path d="M{x_of(stop):.1f},{top} H{RIGHT} v{ROW - 1} H{x_of(stop):.1f} z" fill="{after}"/>')
        middle = y + LANES * ROW / 2 + 4
        if number == 0:
            saved = y + LANES * ROW - ROW / 2
            out.append(f'<text x="0" y="{middle - 9}" {text}><tspan font-weight="600" fill="{theme["ink"]}">Stop on lap '
                       f'{stops[0]}–{stops[-2]}</tspan></text><text x="0" y="{middle + 9}" {text}>and on lap {LAST}</text>')
        else:
            out.append(f'<text x="0" y="{middle}" font-weight="600" fill="{theme["ink"]}">'
                       f'Stop on lap {stops[0]}–{stops[-1]}</text>')
            out.append(f'<path d="M{LEFT},{y} H{x_of(start) - 3:.1f} v{LANES * ROW - 1} H{LEFT} z" fill="none" '
                       f'stroke="{theme["axis"]}" stroke-dasharray="3 3"/>')
            out.append(f'<text x="{(LEFT + x_of(start)) / 2:.1f}" y="{middle}" text-anchor="middle" {text}>'
                       f'as in the row for lap {LAST}</text>')
            arrows.append((x_of(start), y))
        y += LANES * ROW + GAP
    for x, end in arrows:
        out.append(f'<circle cx="{x:.1f}" cy="{saved}" r="4" fill="{theme["ink"]}"/>'
                   f'<path d="M{x:.1f},{saved} V{end - 2} m-4,-5 l4,5 l4,-5" fill="none" stroke="{theme["ink"]}" '
                   f'stroke-width="1.5"/>')
    ends = {FIRST: (LEFT, "start"), FINISH: (RIGHT, "end")}
    for lap in [FIRST, *(stops[0] for stops in parts[1:]), FINISH]:
        x, anchor = ends.get(lap, (x_of(lap), "middle"))
        out.append(f'<text x="{x:.1f}" y="{y + 10}" text-anchor="{anchor}" {text}>lap {lap}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    parts = groups()
    simulated = sum(LANES * (FINISH + 1 - (FIRST if i == 0 else stops[0])) for i, stops in enumerate(parts))
    print(f"{simulated:,} of {sum(map(len, parts)) * (FINISH + 1 - FIRST):,} laps")
    for name, theme in THEMES.items():
        path = ROOT / "docs" / f"plans_{name}.svg"
        path.write_text(draw(theme, BLUES[name]), encoding="utf-8", newline="\n")
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
