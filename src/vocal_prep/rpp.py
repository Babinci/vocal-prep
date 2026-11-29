"""Minimal, lossless REAPER .rpp handling for rec_booth exports.

Reads tracks / items / takes (with SOFFS, POSITION and the source FILE) and writes a
sibling project in which every item that plays a processed recording gets one more
TAKE: same SOFFS / PLAYRATE / CHANMODE, the enhanced file as its source, a new GUID,
and (optionally) TAKE SEL so it is the take that plays. Every other line of the
project is copied byte for byte, so the original take is still there, unchanged:
press T in REAPER (or right-click > Take) to switch.

The enhanced media has exactly the sample count of the original recording, so the
same SOFFS lands every sample at the same project time.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

NAMESPACE = uuid.UUID("6f3c3b8e-2f1e-4f7a-9c55-7a1d1c0de0a1")   # vocal_prep's own uuid5 namespace


@dataclass
class Take:
    first_line: int            # index of NAME (first take) or TAKE line
    end_line: int              # index after the take's last line
    selected: bool
    name: str = ""
    soffs: float = 0.0
    playrate_line: str = ""
    chanmode_line: str = ""
    volpan_line: str = ""
    file: str | None = None


@dataclass
class Item:
    track: str
    start_line: int            # "<ITEM"
    end_line: int              # its closing ">"
    position: float = 0.0
    length: float = 0.0
    takes: list[Take] = field(default_factory=list)


@dataclass
class Project:
    path: Path
    lines: list[str]
    items: list[Item]
    newline: str

    def tracks(self) -> list[str]:
        out = []
        for it in self.items:
            if it.track not in out:
                out.append(it.track)
        return out


_q = re.compile(r'^\s*FILE\s+(?:"([^"]*)"|\'([^\']*)\'|`([^`]*)`|(\S+))')


def _unquote(rest: str) -> str:
    rest = rest.strip()
    if rest and rest[0] in "\"'`":
        end = rest.find(rest[0], 1)
        return rest[1:end] if end > 0 else rest[1:]
    return rest.split()[0] if rest else ""


def parse(path: Path) -> Project:
    raw = Path(path).read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.split(newline)
    items: list[Item] = []
    stack: list[tuple[str, int]] = []      # (chunk name, line index)
    track_name = ""
    cur_item: Item | None = None
    cur_take: Take | None = None
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("<"):
            name = s[1:].split()[0] if len(s) > 1 else ""
            stack.append((name, i))
            if name == "ITEM":
                cur_item = Item(track=track_name, start_line=i, end_line=-1)
                cur_take = None
            continue
        if s == ">":
            name, start = stack.pop()
            if name == "ITEM" and cur_item is not None:
                if cur_take is not None:
                    cur_take.end_line = i
                cur_item.end_line = i
                items.append(cur_item)
                cur_item, cur_take = None, None
            elif name == "TRACK":
                track_name = ""
            continue
        depth = [n for n, _ in stack]
        if depth and depth[-1] == "TRACK" and s.startswith("NAME "):
            track_name = _unquote(s[5:])
            continue
        if cur_item is None:
            continue
        if depth[-1] == "ITEM":
            key = s.split(" ", 1)[0]
            rest = s[len(key):].strip()
            if key == "POSITION":
                cur_item.position = float(rest)
            elif key == "LENGTH":
                cur_item.length = float(rest)
            elif key in ("TAKE",):
                if cur_take is not None:
                    cur_take.end_line = i
                cur_take = Take(first_line=i, end_line=-1, selected=("SEL" in rest.split()))
                cur_item.takes.append(cur_take)
            elif key == "NAME":
                if cur_take is None:          # first take starts at its NAME line
                    cur_take = Take(first_line=i, end_line=-1, selected=False)
                    cur_item.takes.append(cur_take)
                cur_take.name = _unquote(rest)
            elif cur_take is not None:
                if key == "SOFFS":
                    cur_take.soffs = float(rest.split()[0])
                elif key == "PLAYRATE":
                    cur_take.playrate_line = s
                elif key == "CHANMODE":
                    cur_take.chanmode_line = s
                elif key == "VOLPAN":
                    cur_take.volpan_line = s
        elif depth[-1] == "SOURCE" and cur_take is not None and s.startswith("FILE"):
            cur_take.file = _unquote(s[4:])
    # first take is selected when no other take says SEL
    for it in items:
        if it.takes and not any(t.selected for t in it.takes):
            it.takes[0].selected = True
    return Project(path=Path(path), lines=lines, items=items, newline=newline)


def quote(s: str) -> str:
    """REAPER string quoting (same rule as rec_booth's exporter)."""
    clean = s.replace("\n", " ").replace("\r", " ")
    if not clean:
        return '""'
    for q in ('"', "'", "`"):
        if q not in clean:
            return f"{q}{clean}{q}"
    return '"' + clean.replace('"', "'") + '"'


def take_guid(*parts: str) -> str:
    return "{" + str(uuid.uuid5(NAMESPACE, "\x1f".join(parts))).upper() + "}"


def add_takes(proj: Project, mapping: dict[str, str], take_label: str, select: bool = True,
              guid_seed: str = "") -> tuple[str, int]:
    """Return the text of a sibling project with an enhanced take added to every item
    whose takes play a file in ``mapping`` (original FILE string -> enhanced FILE string).
    The new take copies the original take's SOFFS / PLAYRATE / CHANMODE / VOLPAN.
    """
    lines = list(proj.lines)
    inserts: dict[int, list[str]] = {}       # insert before this line index
    deselect: list[int] = []
    added = 0
    for it in proj.items:
        indent = _indent(lines[it.start_line]) + "  "
        new_block: list[str] = []
        sel_take = next((t for t in it.takes if t.selected), None)
        for k, t in enumerate(it.takes):
            if t.file is None or t.file not in mapping:
                continue
            make_sel = select and (t is sel_take)
            new_block += [
                indent + ("TAKE SEL" if make_sel else "TAKE"),
                indent + "NAME " + quote(f"{t.name} {take_label}".strip()),
                indent + (t.volpan_line or "VOLPAN 1 0 1 -1"),
                indent + f"SOFFS {_num(t.soffs)}",
                indent + (t.playrate_line or "PLAYRATE 1 1 0 -1 0 0.0025"),
                indent + (t.chanmode_line or "CHANMODE 0"),
                indent + "GUID " + take_guid(guid_seed, str(proj.path.name), str(it.start_line), str(k), mapping[t.file]),
                indent + "<SOURCE WAVE",
                indent + "  FILE " + quote(mapping[t.file]),
                indent + ">",
            ]
            added += 1
            if make_sel:
                for t2 in it.takes:
                    if t2.selected and lines[t2.first_line].strip().startswith("TAKE"):
                        deselect.append(t2.first_line)
        if new_block:
            inserts[it.end_line] = new_block
    for i in deselect:
        lines[i] = lines[i].replace("TAKE SEL", "TAKE")
    out: list[str] = []
    for i, line in enumerate(lines):
        if i in inserts:
            out.extend(inserts[i])
        out.append(line)
    return proj.newline.join(out), added


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _num(v: float) -> str:
    s = f"{v:.10f}".rstrip("0").rstrip(".")
    return s if s else "0"


def vocal_files(proj: Project, beat_track_regex: str = r"^beat$") -> tuple[list[str], list[str]]:
    """(beat files, vocal files) referenced by the project, in first-use order."""
    rx = re.compile(beat_track_regex, re.IGNORECASE)
    beat, voc = [], []
    for it in proj.items:
        for t in it.takes:
            if not t.file:
                continue
            dst = beat if rx.search(it.track or "") else voc
            if t.file not in dst:
                dst.append(t.file)
    voc = [v for v in voc if v not in beat]
    return beat, voc


def placement_prior(proj: Project, file: str) -> list[float]:
    """Candidate 'take time minus beat time' offsets (s) for a recording, from its items:
    beat_time = POSITION + (take_time - SOFFS)  =>  lag = SOFFS - POSITION."""
    out = []
    for it in proj.items:
        for t in it.takes:
            if t.file == file:
                out.append(round(t.soffs - it.position, 6))
    return out
