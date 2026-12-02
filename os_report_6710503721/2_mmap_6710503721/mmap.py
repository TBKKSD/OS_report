"""Visualize Linux process memory from /proc/PID/smaps (standard library only)."""

import argparse
from collections import defaultdict
from datetime import datetime
import html
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

HEADER = re.compile(r"^([0-9a-fA-F]+)-([0-9a-fA-F]+)\s+([r-][w-][x-][ps])\s+")
METRICS = ("Size", "Rss", "Pss")


def parse_smaps(lines):
    regions = []
    current = None
    for line in lines:
        if HEADER.match(line):
            fields = line.rstrip("\n").split(maxsplit=5)
            start, end = (int(value, 16) for value in fields[0].split("-"))
            name = fields[5] if len(fields) == 6 else "[anonymous]"
            if name == "[heap]":
                kind = "heap"
            elif name.startswith("[stack"):
                kind = "stack"
            elif int(fields[4]) != 0:
                kind = "file"
            elif name == "[anonymous]" or name.startswith("[anon:"):
                kind = "anonymous"
            else:
                kind = "special"
            current = dict(start=start, end=end, permissions=fields[1],
                           name=name, kind=kind)
            regions.append(current)
        elif current is not None and ":" in line:
            key, value = line.split(":", 1)
            if key in METRICS:
                parts = value.split()
                if len(parts) != 2 or parts[1] != "kB":
                    raise ValueError(f"Unexpected unit for {key} in smaps")
                current[key] = int(parts[0]) * 1024
    for region in regions:
        if any(key not in region for key in METRICS):
            raise ValueError("Incomplete smaps region: Size, Rss, and Pss are required")
    return regions


def read_memory_map(pid):
    with Path(f"/proc/{pid}/smaps").open(encoding="utf-8", errors="replace") as source:
        return parse_smaps(source)


def format_bytes(size):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.2f} {unit}"
        size /= 1024


def summarize(regions):
    totals = {key: sum(region[key] for region in regions) for key in METRICS}
    by_type = defaultdict(lambda: dict.fromkeys(METRICS, 0))
    for region in regions:
        for key in METRICS:
            by_type[region["kind"]][key] += region[key]
    return totals, by_type


def visible_regions(regions, sort, limit):
    key = {"address": "start", "rss": "Rss", "size": "Size"}[sort]
    return sorted(regions, key=lambda region: region[key], reverse=sort != "address")[:limit]


def display_memory_map(pid, regions, visible, captured):
    totals, by_type = summarize(regions)
    print(f"Memory map — PID {pid} — {captured}")
    print(f"{'Type':<12} {'Virtual size':>14} {'RSS':>14} {'PSS':>14}")
    for kind, values in sorted(by_type.items()):
        print(f"{kind:<12} " + " ".join(f"{format_bytes(values[key]):>14}" for key in METRICS))
    print(f"{'TOTAL':<12} " + " ".join(f"{format_bytes(totals[key]):>14}" for key in METRICS))
    print("\nVirtual size = mapped address space; RSS = resident RAM (includes shared pages).")
    print("PSS = resident memory with shared pages apportioned between processes.")
    print("\nStart address      End (exclusive)     Perm   Virtual size           RSS           PSS  Mapping")
    for region in visible:
        values = " ".join(f"{format_bytes(region[key]):>13}" for key in METRICS)
        print(f"0x{region['start']:016x} 0x{region['end']:016x} {region['permissions']} {values}  {region['name']}")
    print(f"\nShowing {len(visible)} of {len(regions)} regions; totals include all regions.")


def render_html(pid, regions, visible, captured, watch):
    escape = html.escape
    totals, by_type = summarize(regions)
    refresh = f'<meta http-equiv="refresh" content="{watch:g}">' if watch else ""
    cards = "".join(f'<div class="card"><span>{label}</span><strong>{format_bytes(totals[key])}</strong></div>'
                    for key, label in zip(METRICS, ("Virtual size", "Resident RAM · RSS", "Proportional share · PSS")))
    summary = "".join('<tr><th scope="row">' + escape(kind) + '</th>' +
                      ''.join(f'<td>{format_bytes(values[key])}</td>' for key in METRICS) + '</tr>'
                      for kind, values in sorted(by_type.items()))
    scale = max((region[key] for region in visible for key in METRICS), default=1) or 1
    charts = []
    for region in visible:
        bars = "".join(
            f'<div class="metric"><span>{label}</span><div class="track"><div class="bar {key.lower()}" '
            f'style="width:{region[key] / scale * 100:.4f}%"></div></div><span>{format_bytes(region[key])}</span></div>'
            for key, label in zip(METRICS, ("Virtual", "RSS", "PSS")))
        charts.append(f'<article><h3>{escape(region["name"])}</h3><p class="detail">'
                      f'0x{region["start"]:016x}–0x{region["end"]:016x} (end exclusive) · '
                      f'{escape(region["permissions"])} · {escape(region["kind"])}</p>{bars}</article>')
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
{refresh}<title>Memory map · PID {pid}</title><style>
* {{box-sizing:border-box}} body {{margin:0;background:#f3f6fa;color:#16283c;font:16px system-ui,sans-serif}}
main {{max-width:1100px;margin:auto;padding:32px 20px}} h1 {{margin-bottom:8px}} h2 {{margin-top:32px}}
.cards {{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:24px 0}}
.card,article {{background:white;border:1px solid #dce3ec;border-radius:12px;padding:20px}}
.card span {{display:block;color:#53657a}} strong {{display:block;font-size:28px;margin-top:8px}}
table {{width:100%;border-collapse:collapse;background:white}} th,td {{text-align:left;padding:12px;border-bottom:1px solid #dce3ec}}
article {{margin:16px 0}} h3 {{margin:0;overflow-wrap:anywhere}} .detail {{font:13px monospace;overflow-wrap:anywhere;color:#53657a}}
.metric {{display:grid;grid-template-columns:55px 1fr 110px;align-items:center;gap:12px;margin:8px 0;font-size:14px}}
.track {{height:14px;background:#edf1f6;border-radius:3px;overflow:hidden}} .bar {{height:100%}}
.size {{background:#4263eb}} .rss {{background:#0b8069}} .pss {{background:#a25319}}
.note {{color:#53657a;line-height:1.6}} @media(max-width:600px) {{.cards {{grid-template-columns:1fr}} .metric {{gap:6px;grid-template-columns:45px 1fr 95px}} strong {{font-size:24px}}}}
</style></head><body><main><h1>Process memory map</h1>
<p class="note">PID {pid} · Captured {escape(captured)}</p><div class="cards">{cards}</div>
<p class="note">Virtual size is mapped address space. RSS measures resident RAM and includes shared pages.
PSS apportions shared resident pages between processes. Kernel counters may exclude some special mappings,
such as explicit HugeTLB pages. This is a changing process snapshot, not an atomic measurement.</p>
<h2>Memory by mapping type</h2><table><thead><tr><th scope="col">Type</th><th scope="col">Virtual size</th>
<th scope="col">RSS</th><th scope="col">PSS</th></tr></thead><tbody>{summary}</tbody></table>
<h2>Memory regions</h2><p class="note">Showing {len(visible)} of {len(regions)} regions. Totals include all regions.
All region bars use the same scale: full width = {format_bytes(scale)}. Blue = virtual, green = RSS, brown = PSS.</p>
{''.join(charts)}<p class="note">Permissions: r = read, w = write, x = execute, p = private, s = shared.
{'Auto-refresh is enabled while the monitoring command is running.' if watch else 'Snapshot report.'}</p>
</main></body></html>'''


def write_html(path, content):
    # Replace the report atomically so browser refreshes never see a partial file.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as output:
            temporary = Path(output.name)
            output.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, default=os.getpid(), help="process to inspect (default: itself)")
    parser.add_argument("--limit", type=int, default=60, help="maximum displayed regions (default: 60)")
    parser.add_argument("--sort", choices=("address", "rss", "size"), default="rss", help="region order (default: largest RSS first)")
    parser.add_argument("--watch", type=float, default=0, help="refresh interval in seconds; 0 = snapshot")
    parser.add_argument("--output", type=Path, help="write an HTML report; watch mode updates the same file")
    args = parser.parse_args()
    if args.pid <= 0 or args.limit <= 0:
        parser.error("pid and limit must be positive")
    if not math.isfinite(args.watch) or args.watch < 0:
        parser.error("watch must be a finite non-negative number")
    if not sys.platform.startswith("linux"):
        parser.error("Linux with /proc and smaps support is required")
    try:
        while True:
            regions = read_memory_map(args.pid)
            captured = datetime.now().astimezone().isoformat(timespec="seconds")
            visible = visible_regions(regions, args.sort, args.limit)
            if args.watch and sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            display_memory_map(args.pid, regions, visible, captured)
            if args.output:
                write_html(args.output, render_html(args.pid, regions, visible, captured, args.watch))
                print(f"HTML report: {args.output.resolve()}")
            if not args.watch:
                break
            print(f"Refreshing every {args.watch:g}s; Ctrl+C to stop.", flush=True)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        print("Check that the process exists, smaps is available, you have read permission, and the output directory exists and is writable.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
