import csv
import io
from html import escape

from .storage import atomic


def write_table(path, rows):
    if not rows:
        return
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, lambda stream: stream.write(out.getvalue().encode()))


def line_plot(path, title, x_label, y_label, series, *, log_x=False, continuous_x=False):
    """Render a static line chart alongside its source CSV."""
    from math import log10

    series = {key: [(x, y) for x, y in values if y is not None] for key, values in series.items()}
    series = {key: values for key, values in series.items() if values}
    if not series:
        return
    xs = sorted({x for values in series.values() for x, _ in values})
    ys = [y for values in series.values() for _, y in values]
    lower, upper = min(0, min(ys)), max(ys)
    if upper <= lower:
        upper = lower + 1
    transform = log10 if log_x else float
    left, right, top, bottom = 70, 630, 45, 260

    def px(x):
        span = transform(xs[-1]) - transform(xs[0])
        return left + (right - left) * ((transform(x) - transform(xs[0])) / span if span else 0.5)

    def py(y):
        return bottom - (bottom - top) * (y - lower) / (upper - lower)

    width, height = 1000, max(322, 70 + len(series) * 16)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="12">'
           f'<rect width="{width}" height="{height}" fill="white"/>',
           f'<text x="{left}" y="23" font-size="16">{escape(title)}</text>',
           f'<path d="M{left},{top} V{bottom} H{right}" fill="none" stroke="#333"/>',
           f'<text x="{(left + right) / 2}" y="305" text-anchor="middle">{escape(x_label)}</text>',
           f'<text x="14" y="150" transform="rotate(-90 14 150)" text-anchor="middle">{escape(y_label)}</text>']
    for i in range(5):
        y = lower + (upper - lower) * i / 4
        svg.append(f'<path d="M{left},{py(y):.2f} H{right}" stroke="#ddd"/>'
                   f'<text x="61" y="{py(y) + 4:.2f}" text-anchor="end">{y:.3g}</text>')
    ticks = [(x, str(x)) for x in xs]
    if continuous_x and len(xs) > 1:
        minimum, maximum = transform(xs[0]), transform(xs[-1])
        tick_positions = [minimum + (maximum - minimum) * i / 5 for i in range(6)]
        tick_values = [10**value if log_x else value for value in tick_positions]
        ticks = [(value, f"{value:.3g}") for value in tick_values]
    for x, label in ticks:
        svg.append(f'<text x="{px(x):.2f}" y="279" text-anchor="middle">{label}</text>')
    for i, (label, values) in enumerate(sorted(series.items())):
        color = f'hsl({(i * 137.5) % 360:.1f},65%,38%)'
        points = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in sorted(values))
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.5"/>')
        for x, y in values:
            svg.append(f'<circle cx="{px(x):.2f}" cy="{py(y):.2f}" r="2" fill="{color}"/>')
        svg.append(f'<text x="650" y="{55+i*16}" fill="{color}">{escape(label)}</text>')
    svg.append("</svg>\n")
    atomic(path, lambda stream: stream.write("\n".join(svg).encode()))


def oracle_reports(root, rows):
    write_table(root / "oracle.csv", rows)
    for group in {row["group"] for row in rows}:
        spec, efficiency = {}, {}
        for row in rows:
            if row["group"] != group:
                continue
            name = row["candidate"]
            if row["displacement"] is not None:
                name += f" Δ={row['displacement']:+d}"
            if row["k"] == 1:
                spec.setdefault(name, []).append((row["t"], row["specification"]))
            efficiency.setdefault(f"{name}, t={row['t']}", []).append((row["k"], row["efficiency"]))
        line_plot(root / f"oracle-{group}-specification.svg", group, "Prefix length", "Mean specification (nats)", spec)
        for t in sorted({row["t"] for row in rows if row["group"] == group}):
            by_prefix = {key: points for key, points in efficiency.items() if key.endswith(f", t={t}")}
            line_plot(root / f"oracle-{group}-t{t}-efficiency.svg", f"{group} at t={t}",
                      "Lookahead", "Lookahead efficiency", by_prefix)


def scaling_reports(root, rows):
    write_table(root / "scaling.csv", rows)
    for group in {row["group"] for row in rows}:
        for key in ("kl", "violation", "spearman"):
            series = {}
            for row in rows:
                if row["group"] == group:
                    series.setdefault(row["architecture"], []).append((row["size"], row[key]))
            line_plot(root / f"scaling-{group}-{key}.svg", group, "Training episodes (log scale)", key, series, log_x=True)
