"""
Extract 3-column qualitative examples (Original | XARELLO no-defence | XARELLO + MACABEU)
from raw_*.tsv files for the paper.

Format of raw_*.tsv (no header), one row per attacked example:
  col 0: BLEURT score (float)
  col 1: original text with <token> markers around CHANGED spans
  col 2: perturbed text with <token> markers around REPLACEMENT spans

The same example may appear at different row indices across the three files
(no-defence vs offline MACABEU vs online MACABEU), because attacker stops
early on different examples. We join on the plain (de-bracketed) original
text and emit one example per task that exists in BOTH no-defence and
online-MACABEU files.

Usage:
    python paper_assets/extract_qualitative_examples.py \
        --xarello_root ../xarello/results \
        --victim BiLSTM \
        --out paper_assets/tab_qualitative_bilstm.tex
"""
import argparse
import csv
import re
from pathlib import Path

TASKS = ["PR2", "FC", "HN", "RD"]
TASK_LABELS = {
    "PR2": "Propaganda (PR2)",
    "FC": "Fact-checking (FC)",
    "HN": "Hyperpartisan (HN)",
    "RD": "Rumour (RD)",
}

_LDOTS_SENTINEL = "\x00LDOTS\x00"
_BRACKET = re.compile(r"<([^<>]*)>")


def latex_escape(s: str) -> str:
    s = s.replace("\\", r"\textbackslash{}")
    for ch, esc in [("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                    ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                    ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(ch, esc)
    return s


def strip_brackets(text: str) -> str:
    return _BRACKET.sub(lambda m: m.group(1), text)


def _drop_orphan_brackets(s: str) -> str:
    """Strip orphan `<` or `>` left over when truncate() cuts mid-span."""
    spans: list[str] = []

    def save(m):
        spans.append(m.group(0))
        return f"\x01{len(spans) - 1}\x02"

    masked = _BRACKET.sub(save, s)
    masked = masked.replace("<", "").replace(">", "")
    return re.sub(r"\x01(\d+)\x02", lambda m: spans[int(m.group(1))], masked)


def bold_changed(text: str) -> str:
    text = _drop_orphan_brackets(text)
    parts, cursor = [], 0
    for m in _BRACKET.finditer(text):
        parts.append(latex_escape(text[cursor:m.start()]))
        parts.append(r"\textbf{" + latex_escape(m.group(1)) + r"}")
        cursor = m.end()
    parts.append(latex_escape(text[cursor:]))
    return "".join(parts).replace(latex_escape(_LDOTS_SENTINEL), r"[\ldots]")


def _visible_to_raw_positions(text: str) -> list[int]:
    """Map visible char index -> raw byte index in `text` (with brackets).
    Returns list of length `visible_len + 1`; last entry is `len(text)`."""
    positions = []
    for raw, c in enumerate(text):
        if c in "<>":
            continue
        positions.append(raw)
    positions.append(len(text))
    return positions


def windowed(text: str, start_visible: int, length: int) -> str:
    """Return `text` sliced to visible chars [start_visible, start_visible+length),
    with _LDOTS_SENTINEL prefix/suffix where truncated. Works with plain or
    bracketed text — orphan brackets are cleaned later by _drop_orphan_brackets."""
    pos_map = _visible_to_raw_positions(text)
    total_visible = len(pos_map) - 1
    if start_visible <= 0 and total_visible <= length:
        return text

    start_visible = max(0, min(start_visible, total_visible))
    end_visible = min(start_visible + length, total_visible)
    raw_start = pos_map[start_visible]
    raw_end = pos_map[end_visible]
    chunk = text[raw_start:raw_end]

    # Snap end to a word boundary so we don't cut mid-token
    if end_visible < total_visible:
        last_space = chunk.rfind(" ")
        if last_space > len(chunk) // 2:
            chunk = chunk[:last_space]
    # Snap start to a word boundary if the window is shifted
    if start_visible > 0:
        first_space = chunk.find(" ")
        if 0 <= first_space <= 25:
            chunk = chunk[first_space + 1:]

    prefix = (_LDOTS_SENTINEL + " ") if start_visible > 0 else ""
    suffix = (" " + _LDOTS_SENTINEL) if end_visible < total_visible else ""
    return prefix + chunk + suffix


def load_indexed(path: Path) -> dict[str, tuple[float, str]]:
    """Return {plain_original_text: (score, perturbed_with_markers)}."""
    out = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 3:
                continue
            score, original, perturbed = row[0], row[1], row[2]
            try:
                score = float(score)
            except ValueError:
                continue
            key = strip_brackets(original).strip()
            if key and key not in out:
                out[key] = (score, perturbed)
    return out


def _is_substantive(span: str) -> bool:
    """A change is 'substantive' if it contains at least one alphabetic char.
    Filters out edits that are pure punctuation/whitespace/tokenization noise."""
    return any(c.isalpha() for c in span)


def _first_substantive_visible_pos(perturbed: str) -> int | None:
    """Visible-char position of the first substantive bracketed change, or None."""
    for m in _BRACKET.finditer(perturbed):
        if _is_substantive(m.group(1)):
            return len(strip_brackets(perturbed[:m.start()]))
    return None


def _count_substantive_in_window(perturbed: str, start: int, end: int) -> int:
    n = 0
    for m in _BRACKET.finditer(perturbed):
        pos = len(strip_brackets(perturbed[:m.start()]))
        if pos < start:
            continue
        if pos >= end:
            break
        if _is_substantive(m.group(1)):
            n += 1
    return n


def _visible_char_diff(a: str, b: str) -> int:
    """Number of characters that differ in the aligned prefix of a and b."""
    n = min(len(a), len(b))
    diff = sum(1 for x, y in zip(a[:n], b[:n]) if x != y)
    return diff + abs(len(a) - len(b))


def _compute_window_start(p_base: str, p_online: str, max_chars: int) -> int:
    """Anchor the visible window on the earliest substantive change shared by both
    perturbations, so the bold edits actually appear inside the cell."""
    anc_b = _first_substantive_visible_pos(p_base)
    anc_o = _first_substantive_visible_pos(p_online)
    if anc_b is None or anc_o is None:
        return 0
    anchor = min(anc_b, anc_o)
    if anchor <= max_chars * 0.6:
        return 0
    return max(0, anchor - 30)


def pick_example(no_def: dict, online: dict, max_chars: int,
                 min_extra_subst: int = 1,
                 min_visible_diff: int = 4):
    """Pick an example that best illustrates the defence effect.

    Selection criteria:
      1. Original text length in [40, max_chars * 4] so it isn't trivially short.
      2. Both perturbations contain a substantive bracketed change.
      3. The visible window (anchored on the earliest substantive change) shows
         at least one substantive change in BOTH perturbations.
      4. Visible (windowed) text differs by >= min_visible_diff chars.
      5. Online has >= min_extra_subst more substantive changes than no-defence,
         OR the visible char diff is >= 50 (forced to attack a different region).

    Score: (extra substantive changes) + 0.5 * (visible char diff / 50) + 0.3 * BLEURT
    """
    candidates = []
    for key, (s_off, p_off) in no_def.items():
        # No upper bound on length — windowing handles long texts.
        if key not in online or len(key) < 40:
            continue
        s_on, p_on = online[key]
        if "<" not in p_off or "<" not in p_on:
            continue

        window_start = _compute_window_start(p_off, p_on, max_chars)
        window_end = window_start + max_chars

        n_off = _count_substantive_in_window(p_off, window_start, window_end)
        n_on = _count_substantive_in_window(p_on, window_start, window_end)
        if n_off < 1 or n_on < 1:
            continue

        vis_off = strip_brackets(p_off)[window_start:window_end]
        vis_on = strip_brackets(p_on)[window_start:window_end]
        v_diff = _visible_char_diff(vis_off, vis_on)

        extra_subst = n_on - n_off
        # Accept if the visible window has a clear difference EITHER in pure
        # character count OR in number of substantive bold spans. The latter
        # rescues cases (BERT-style swaps) where total chars changed is tiny
        # but the bold spans clearly carry the qualitative story.
        if extra_subst < min_extra_subst and v_diff < 50:
            continue
        if v_diff < min_visible_diff and extra_subst < 2:
            continue

        bleurt = (s_off + s_on) / 2
        score = extra_subst + 0.5 * (v_diff / 50.0) + 0.3 * bleurt
        candidates.append((score, n_on, n_off, v_diff, bleurt,
                           key, p_off, p_on, window_start))

    candidates.sort(reverse=True)
    if not candidates:
        return None
    _, _, _, _, _, key, p_off, p_on, window_start = candidates[0]
    return key, p_off, p_on, window_start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xarello_root", default="../xarello/results")
    ap.add_argument("--victim", default="BiLSTM",
                    choices=["BiLSTM", "BERT", "GEMMA"])
    ap.add_argument("--out", default="paper_assets/tab_qualitative_bilstm.tex")
    ap.add_argument("--max_chars", type=int, default=180)
    ap.add_argument("--baseline", default="auto",
                    choices=["auto", "none", "offline"],
                    help="Baseline for middle column. 'none' = XARELLO undefended "
                         "(only available for BiLSTM); 'offline' = XARELLO vs offline "
                         "MACABEU; 'auto' picks 'none' for BiLSTM, 'offline' otherwise.")
    args = ap.parse_args()

    root = Path(args.xarello_root)
    vsuffix = "" if args.victim == "BiLSTM" else f"/{args.victim}"

    baseline = args.baseline
    if baseline == "auto":
        baseline = "none" if args.victim == "BiLSTM" else "offline"

    if baseline == "none":
        baseline_dir = root / "xarello_vs_static"
        baseline_pattern = "raw_{task}_True_XARELLO_{v}.tsv"
        baseline_label = "XARELLO (no defence)"
    else:
        baseline_dir = Path(str(root / "xarello_vs_macabeu") + vsuffix)
        baseline_pattern = "raw_{task}_True_XARELLO_{v}_macabeu.tsv"
        baseline_label = "XARELLO vs.\\ offline MACABEU"

    online_dir = Path(str(root / "xarello_vs_macabeu_online") + vsuffix)

    rows = []
    for task in TASKS:
        baseline_path = baseline_dir / baseline_pattern.format(task=task, v=args.victim)
        online_path = online_dir / f"raw_{task}_True_XARELLO_{args.victim}_macabeu_online.tsv"
        baseline_data = load_indexed(baseline_path)
        online = load_indexed(online_path)
        if not baseline_data or not online:
            print(f"[skip] {task}: missing data "
                  f"({len(baseline_data)} baseline, {len(online)} online)")
            continue
        pick = pick_example(baseline_data, online, args.max_chars)
        if pick is None:
            print(f"[skip] {task}: no overlapping example")
            continue
        original, p_base, p_online, window_start = pick
        rows.append((task, original, p_base, p_online, window_start))
        n_b = len(_BRACKET.findall(p_base))
        n_o = len(_BRACKET.findall(p_online))
        print(f"[ok]   {task}: matched ({len(original)} chars, "
              f"baseline {n_b} changes, online {n_o} changes, "
              f"window_start={window_start})")

    out_lines = [
        r"% Auto-generated by paper_assets/extract_qualitative_examples.py",
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\begin{tabular}{p{0.07\linewidth} p{0.29\linewidth} p{0.29\linewidth} p{0.29\linewidth}}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Original} & \textbf{" + baseline_label + r"} & \textbf{XARELLO vs.\ online MACABEU} \\",
        r"\midrule",
    ]
    for task, original, p_base, p_online, window_start in rows:
        plain = strip_brackets(original)
        orig_clean = latex_escape(windowed(plain, window_start, args.max_chars))
        orig_clean = orig_clean.replace(latex_escape(_LDOTS_SENTINEL), r"[\ldots]")
        col_base = bold_changed(windowed(p_base, window_start, args.max_chars))
        col_online = bold_changed(windowed(p_online, window_start, args.max_chars))
        out_lines.append(
            f"{TASK_LABELS[task]} & {orig_clean} & {col_base} & {col_online} \\\\"
        )
        out_lines.append(r"\midrule")
    if out_lines[-1] == r"\midrule":
        out_lines.pop()
    out_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Qualitative comparison on \textsc{" + args.victim + r"}: original text, the adversarial example XARELLO produces against the " + ("undefended classifier" if baseline == "none" else "offline MACABEU defender") + r", and the adversarial example it produces against an online MACABEU defender. Tokens that differ from the original are shown in \textbf{bold}.}",
        r"\label{tab:qualitative-" + args.victim.lower() + r"}",
        r"\end{table*}",
    ]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
