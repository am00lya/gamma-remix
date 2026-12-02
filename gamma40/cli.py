"""Command-line interface: ``gamma40 modulate | verify | compare | sweep``.

Every user error (missing or undecodable file, missing ffmpeg or Demucs, bad parameter
values) is reported as one line on stderr with a non-zero exit code, never a traceback.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import soundfile as sf

from gamma40 import __version__, audio_io, loudness, pipeline, stems, verify

PROG = "gamma40"
DEFAULT_DEPTHS = (0.1, 0.25, 0.5, 0.75, 1.0)
DEFAULT_LAYER_DBS = (-30.0, -25.0, -20.0, -15.0, -10.0)
CSV_NAME = "sweep.csv"
_LIST_OPTIONS = ("--depths", "--layer-dbs")

_DESCRIPTION = """\
Add a 40 Hz amplitude modulation to audio, and measure the 40 Hz component of an audio
file's amplitude envelope. Run "gamma40 COMMAND --help" for the options of each command."""

_EXAMPLES = """\
examples:
  gamma40 modulate in.wav out.wav --mode band --depth 0.5 --band 300 2000
  gamma40 modulate in.mp3 out.wav --mode stems --stems other,bass --depth 0.7
  gamma40 modulate in.wav out.wav --mode layer --layer-db -18
  gamma40 modulate in.wav sham.wav --mode full --depth 0.5 --freq 37
  gamma40 verify out.wav --json
  gamma40 compare in.wav out.wav
  gamma40 sweep in.wav outdir/ --mode band --depths 0.1,0.25,0.5,0.75,1.0"""


class CliError(Exception):
    """A user-facing error; its message is printed as one line."""


class _Formatter(argparse.HelpFormatter):
    """Wraps descriptions to the terminal width but prints example blocks verbatim."""

    def _fill_text(self, text: str, width: int, indent: str) -> str:
        if text.startswith("example"):
            return "".join(indent + line for line in text.splitlines(keepends=True))
        return super()._fill_text(text, width, indent)


class _Parser(argparse.ArgumentParser):
    """ArgumentParser whose usage errors are a single line on stderr (exit code 2)."""

    def error(self, message: str) -> None:  # type: ignore[override]
        self.exit(2, f"{self.prog}: error: {message} (see: {self.prog} --help)\n")


# ------------------------------------------------------------------------------ entry


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line with ``argv`` (default ``sys.argv[1:]``); returns the exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(_join_list_options(sys.argv[1:] if argv is None else argv))
    except SystemExit as exc:  # --help, --version, or a usage error
        return exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 2)
    if args.command is None:
        parser.print_help(sys.stderr)
        return 2

    old_showwarning = warnings.showwarning
    warnings.showwarning = _show_warning
    try:
        return args.func(args)
    except CliError as exc:
        return _fail(str(exc))
    except FileNotFoundError as exc:
        return _fail(str(exc) if exc.filename is None else f"file not found: {exc.filename}")
    except audio_io.AudioDecodeError as exc:
        return _fail(str(exc))
    except stems.StemsUnavailableError as exc:
        return _fail(str(exc))
    except (ValueError, sf.LibsndfileError, OSError) as exc:
        return _fail(str(exc))
    except KeyboardInterrupt:
        return _fail("interrupted", code=130)
    except Exception as exc:  # noqa: BLE001 - last resort: still one line, no traceback
        if os.environ.get("GAMMA40_TRACEBACK"):
            raise
        return _fail(
            f"unexpected {type(exc).__name__}: {exc} (set GAMMA40_TRACEBACK=1 for details)"
        )
    finally:
        warnings.showwarning = old_showwarning


def _join_list_options(argv: Sequence[str]) -> list[str]:
    """Turn ``--layer-dbs -24,-12`` into ``--layer-dbs=-24,-12``.

    argparse would otherwise read a value such as ``-24,-12`` as an unknown option.
    """
    out: list[str] = []
    tokens = list(argv)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _LIST_OPTIONS and i + 1 < len(tokens) and tokens[i + 1].startswith("-"):
            out.append(f"{tok}={tokens[i + 1]}")
            i += 2
            continue
        out.append(tok)
        i += 1
    return out


def build_parser() -> argparse.ArgumentParser:
    """The ``gamma40`` argument parser with its four subcommands."""
    parser = _Parser(
        prog=PROG, description=_DESCRIPTION, epilog=_EXAMPLES,
        formatter_class=_Formatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", parser_class=_Parser)

    p = sub.add_parser(
        "modulate", help="write a modulated copy of an audio file",
        description=(
            "Add an amplitude modulation (40 Hz by default) to IN and write the result to OUT. "
            "By default the output is loudness-matched to IN and its true peak is kept at or "
            "below -1 dBTP. The applied gains, the loudness before and after, and the output "
            "true peak are printed."
        ),
        epilog=(
            "examples:\n"
            "  gamma40 modulate in.wav out.wav --mode band --depth 0.5 --band 300 2000\n"
            "  gamma40 modulate in.mp3 out.wav --mode stems --stems other,bass --depth 0.7\n"
            "  gamma40 modulate in.wav out.wav --mode layer --layer-db -18\n"
            "  gamma40 modulate in.wav sham.wav --mode full --depth 0.5 --freq 37"
        ),
        formatter_class=_Formatter,
    )
    p.add_argument("input", metavar="IN", help="input audio file (WAV, FLAC, ...; MP3/M4A/... "
                   "need ffmpeg if libsndfile cannot read them)")
    p.add_argument("output", metavar="OUT", help="output file; the format follows the "
                   "extension (.wav recommended)")
    _add_modulation_args(p, sweep=False)
    p.set_defaults(func=_cmd_modulate)

    p = sub.add_parser(
        "verify", help="measure the modulation at --freq in one file",
        description=(
            "Measure the component at --freq (40 Hz by default) of FILE's amplitude envelope. "
            "Prints snr_db (that component's power relative to the envelope's neighbouring "
            "frequencies; about 0 dB for unmodulated audio) and mod_index (the component's "
            "amplitude relative to the envelope mean; d/(2-d) for sine modulation of depth d "
            "on a steady carrier). Use at least 30 s of audio for a stable reading."
        ),
        epilog="examples:\n  gamma40 verify out.wav\n  gamma40 verify out.wav --json\n"
               "  gamma40 verify sham.wav --freq 37",
        formatter_class=_Formatter,
    )
    p.add_argument("file", metavar="FILE", help="audio file to measure")
    _add_measure_args(p)
    p.add_argument("--json", action="store_true",
                   help="print the result as JSON (the only output on stdout)")
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser(
        "compare", help="measure two files side by side",
        description=(
            "Measure snr_db and mod_index at --freq, integrated loudness (LUFS) and true peak "
            "for files A and B, and print them side by side with the difference B - A."
        ),
        epilog="example:\n  gamma40 compare in.wav out.wav",
        formatter_class=_Formatter,
    )
    p.add_argument("a", metavar="A", help="first audio file (for example, the original)")
    p.add_argument("b", metavar="B", help="second audio file (for example, the modulated copy)")
    _add_measure_args(p)
    p.add_argument("--json", action="store_true",
                   help="print the result as JSON (the only output on stdout)")
    p.set_defaults(func=_cmd_compare)

    p = sub.add_parser(
        "sweep", help="write one modulated file per depth plus sweep.csv",
        description=(
            "Modulate IN once per depth (or, in layer mode, once per bed level), write each "
            "result to OUTDIR, measure each one, and write OUTDIR/sweep.csv with the columns "
            "depth,snr_db,mod_index,lufs followed by true peak, gains and file name. For an "
            "input song.wav the files are named like song_band_d0.500.wav, or "
            "song_layer_-20dB.wav in layer mode (where depth is always 1.0 and a layer_db "
            "column is added). In stems mode the input is separated once and the stems are "
            "reused for every depth."
        ),
        epilog=(
            "examples:\n"
            "  gamma40 sweep in.wav outdir/ --mode band --depths 0.1,0.25,0.5,0.75,1.0\n"
            "  gamma40 sweep in.wav outdir/ --mode full --waveform square\n"
            "  gamma40 sweep in.wav outdir/ --mode layer --layer-dbs -30,-24,-18,-12 "
            "--verify-band 300 2000"
        ),
        formatter_class=_Formatter,
    )
    p.add_argument("input", metavar="IN", help="input audio file")
    p.add_argument("outdir", metavar="OUTDIR", help="directory for the WAV files and sweep.csv "
                   "(created if needed; existing files with the same names are overwritten)")
    _add_modulation_args(p, sweep=True)
    p.add_argument("--verify-freq", type=_verify_freq, default=None, metavar="HZ",
                   help="frequency to measure (default: the same as --freq)")
    p.add_argument("--verify-band", type=_positive_float, nargs=2, metavar=("LO", "HI"),
                   default=None,
                   help="measure only this band of each output (default: the full-band "
                        "envelope, so numbers are comparable across modes)")
    p.set_defaults(func=_cmd_sweep)
    return parser


# --------------------------------------------------------------------------- arguments


def _add_modulation_args(p: argparse.ArgumentParser, *, sweep: bool) -> None:
    g = p.add_argument_group("modulation")
    g.add_argument("--mode", choices=pipeline.MODES, default="band" if sweep else "full",
                   help="full: modulate the whole signal; band: only the --band range; "
                        "stems: only the stems named by --stems (separated with Demucs); "
                        "layer: leave the music unchanged and add a fully modulated noise bed "
                        f"at {'--layer-dbs' if sweep else '--layer-db'} "
                        f"(default: {'band' if sweep else 'full'})")
    if sweep:
        g.add_argument("--depths", type=_depth_list, default=None, metavar="LIST",
                       help="comma-separated depths in [0, 1] (default: "
                            f"{','.join(f'{d:g}' for d in DEFAULT_DEPTHS)}); not used in "
                            "layer mode")
        g.add_argument("--layer-dbs", type=_db_list, default=None, metavar="LIST",
                       help="layer mode only: comma-separated bed levels in dB relative to the "
                            f"input (default: {','.join(f'{v:g}' for v in DEFAULT_LAYER_DBS)})")
    else:
        g.add_argument("--depth", type=_unit_float, default=0.5,
                       help="modulation depth in [0, 1]: the gain dips to 1 - depth once per "
                            "cycle; ignored in layer mode (default: 0.5)")
    g.add_argument("--freq", type=_positive_float, default=40.0, metavar="HZ",
                   help="modulation frequency in Hz (default: 40; use e.g. 37 for a control "
                        "file)")
    g.add_argument("--waveform", choices=("sine", "square"), default="sine",
                   help="shape of the gain envelope (default: sine)")
    g.add_argument("--duty", type=float, default=0.5,
                   help="square only: fraction of each cycle at full level, 0 < duty < 1 "
                        "(default: 0.5)")
    g.add_argument("--ramp-ms", type=float, default=1.0, metavar="MS",
                   help="square only: raised-cosine edge length in ms; 0 = hard edges "
                        "(default: 1.0)")
    g.add_argument("--band", type=_positive_float, nargs=2, metavar=("LO", "HI"),
                   default=(300.0, 2000.0),
                   help="band mode: the band that is modulated; layer mode: the band of the "
                        "noise bed, in Hz (default: 300 2000)")
    g.add_argument("--stems", type=_stem_list, default=("other",), metavar="NAMES",
                   help="stems mode: comma-separated stems to modulate, from "
                        f"{','.join(stems.STEM_NAMES)} (default: other)")
    g.add_argument("--stems-model", default="htdemucs", metavar="NAME",
                   help="stems mode: Demucs model name (default: htdemucs; weights are "
                        "downloaded on first use)")
    g.add_argument("--device", default="cpu",
                   help="stems mode: torch device for Demucs, e.g. cpu, mps, cuda "
                        "(default: cpu)")
    if not sweep:
        g.add_argument("--layer-db", type=_finite_float, default=-20.0, metavar="DB",
                       help="layer mode: noise-bed loudness relative to the input, in dB "
                            "(default: -20)")
    g.add_argument("--depth-min", type=_unit_float, default=None, metavar="X",
                   help="dynamic depth: vary the depth with the input's short-term level, "
                        "from X in quiet passages up to the depth in loud ones (default: off)")
    g.add_argument("--seed", type=int, default=0,
                   help="layer mode: random seed of the noise bed (default: 0)")

    o = p.add_argument_group("level and output")
    o.add_argument("--match-loudness", action=argparse.BooleanOptionalAction, default=True,
                   help="scale the output to the input's integrated loudness (default: on); "
                        "with --no-match-loudness only the peak protection gain is applied")
    o.add_argument("--peak-ceiling", type=_finite_float, default=-1.0, metavar="DBTP",
                   help="maximum true peak of the output in dBTP; the whole file is turned "
                        "down if needed, never clipped (default: -1.0)")
    o.add_argument("--subtype", default="PCM_24",
                   help="output sample format, e.g. PCM_16, PCM_24, FLOAT (default: PCM_24)")


def _add_measure_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--freq", type=_verify_freq, default=40.0, metavar="HZ",
                   help="envelope frequency to measure, 10 < HZ <= 140 (default: 40)")
    p.add_argument("--band", type=_positive_float, nargs=2, metavar=("LO", "HI"), default=None,
                   help="measure only this band of the audio, in Hz (default: full band)")


def _finite_float(text: str) -> float:
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not np.isfinite(v):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {text!r}")
    return v


def _positive_float(text: str) -> float:
    v = _finite_float(text)
    if v <= 0:
        raise argparse.ArgumentTypeError(f"must be greater than 0, got {text!r}")
    return v


def _unit_float(text: str) -> float:
    v = _finite_float(text)
    if not 0.0 <= v <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {text!r}")
    return v


def _verify_freq(text: str) -> float:
    v = _finite_float(text)
    if not 10.0 < v <= 140.0:
        raise argparse.ArgumentTypeError(f"must satisfy 10 < HZ <= 140, got {text!r}")
    return v


def _number_list(text: str, item: Callable[[str], float]) -> tuple[float, ...]:
    parts = [s.strip() for s in text.split(",") if s.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("expected a comma-separated list of numbers")
    values = tuple(item(s) for s in parts)
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"list contains duplicates: {text!r}")
    return values


def _depth_list(text: str) -> tuple[float, ...]:
    return _number_list(text, _unit_float)


def _db_list(text: str) -> tuple[float, ...]:
    return _number_list(text, _finite_float)


def _stem_list(text: str) -> tuple[str, ...]:
    try:
        return pipeline.parse_stem_names(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


# ---------------------------------------------------------------------------- commands


def _cmd_modulate(args: argparse.Namespace) -> int:
    _check_output_format(args.output, args.subtype)
    separator = _separator(args) if args.mode == "stems" else None
    x, sr = audio_io.read_audio(args.input)
    y, info = pipeline.process(
        x, sr, separator=separator, **_process_kwargs(args), depth=args.depth,
        layer_db=args.layer_db,
    )
    _write(args.output, y, sr, args.subtype)

    ch = info["channels"]
    print(f"{args.input} -> {args.output}")
    print(f"  {_describe(info)}; {sr} Hz, {ch} channel{'s' if ch != 1 else ''}, "
          f"{info['duration_s']:.1f} s, {args.subtype}")
    print(f"  gain:      makeup {_db(info['makeup_gain_db'])}, peak trim "
          f"{_db(info['peak_gain_db'])}, total {_db(info['total_gain_db'])}")
    target = "" if info["target_lufs"] is None else "  (target: input loudness)"
    print(f"  loudness:  {_lufs(info['input_lufs'])} -> {_lufs(info['output_lufs'])}{target}")
    print(f"  true peak: {_dbtp(info['output_true_peak_dbfs'])} "
          f"(ceiling {info['peak_ceiling_dbtp']:.1f} dBTP)")
    if info["loudness_target_missed"]:
        _warn_missed(info)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    result = verify.score_file(args.file, freq=args.freq, band=_band(args.band))
    if args.json:
        print(json.dumps({"file": str(args.file), **result.to_dict()}, indent=2))
        return 0
    print(f"{args.file}: {result.freq:g} Hz envelope component  snr_db {result.snr_db:.1f} dB  "
          f"mod_index {result.mod_index:.3f}  ({result.duration_s:.1f} s, "
          f"{_band_text(result.band)})")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    band = _band(args.band)
    rows = {"a": _measure_file(args.a, args.freq, band), "b": _measure_file(args.b, args.freq, band)}
    keys = ("snr_db", "mod_index", "lufs", "true_peak_dbfs")
    diff = {
        k: (None if rows["a"][k] is None or rows["b"][k] is None else rows["b"][k] - rows["a"][k])
        for k in keys
    }
    if args.json:
        print(json.dumps({**rows, "difference": diff}, indent=2))
        return 0

    short_a, short_b = _short_names(args.a, args.b)
    a_name, b_name = f"A  {short_a}", f"B  {short_b}"
    width = max(len(a_name), len(b_name), len("B - A"))
    print(f"{args.freq:g} Hz envelope component, {_band_text(band)}")
    print(f"{'':<{width}}  {'snr_db':>8}  {'mod_index':>9}  {'LUFS':>7}  {'true peak':>10}")
    for name, r in ((a_name, rows["a"]), (b_name, rows["b"])):
        print(f"{name:<{width}}  {r['snr_db']:>8.1f}  {r['mod_index']:>9.3f}  "
              f"{_num(r['lufs'], '.1f'):>7}  {_num(r['true_peak_dbfs'], '.1f') + ' dBTP':>10}")
    print(f"{'B - A':<{width}}  {_num(diff['snr_db'], '+.1f'):>8}  "
          f"{_num(diff['mod_index'], '+.3f'):>9}  {_num(diff['lufs'], '+.1f'):>7}  "
          f"{_num(diff['true_peak_dbfs'], '+.1f') + ' dB':>10}")
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    layer = args.mode == "layer"
    if layer and args.depths is not None:
        raise CliError(
            "--depths has no effect in layer mode (the noise bed is always fully modulated); "
            "sweep the bed level with --layer-dbs instead, e.g. --layer-dbs -30,-24,-18,-12"
        )
    if not layer and args.layer_dbs is not None:
        raise CliError("--layer-dbs only applies to --mode layer; use --depths for this mode")
    depths = args.depths if args.depths is not None else DEFAULT_DEPTHS
    layer_dbs = args.layer_dbs if args.layer_dbs is not None else DEFAULT_LAYER_DBS
    if args.depth_min is not None and not layer and args.depth_min > min(depths):
        raise CliError(f"--depth-min ({args.depth_min:g}) must not exceed the smallest depth "
                       f"({min(depths):g})")
    verify_freq = args.verify_freq if args.verify_freq is not None else args.freq
    if not 10.0 < verify_freq <= 140.0:
        raise CliError(f"cannot measure at {verify_freq:g} Hz (need 10 < HZ <= 140); "
                       "pass --verify-freq")
    _check_output_format("x.wav", args.subtype)

    # In stems mode the separator runs on the first call only (after process() has validated
    # every parameter); later depths reuse the same stems.
    separator = _separate_once(_separator(args)) if args.mode == "stems" else None
    x, sr = audio_io.read_audio(args.input)
    outdir = Path(args.outdir)
    verify_band = _band(args.verify_band)
    kwargs = _process_kwargs(args)

    stem = Path(args.input).stem
    steps = [(1.0, v) for v in layer_dbs] if layer else [(d, None) for d in depths]
    first = "layer_db" if layer else "depth"
    fields = ["depth", "snr_db", "mod_index", "lufs", *(["layer_db"] if layer else []),
              "true_peak_dbfs", "makeup_gain_db", "peak_gain_db", "total_gain_db",
              "loudness_target_missed", "file"]
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"{args.input}: {args.mode} mode, {verify_freq:g} Hz measured on "
          f"{_band_text(verify_band)}")
    print(f"{first:>8}  {'snr_db':>7}  {'mod_index':>9}  {'LUFS':>7}  {'true peak':>10}  file",
          flush=True)
    rows = []
    # The CSV is written row by row, so a failure partway through keeps the finished rows.
    with open(outdir / CSV_NAME, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        fh.flush()
        for depth, layer_db in steps:
            name = (f"{stem}_layer_{layer_db:+g}dB.wav" if layer
                    else f"{stem}_{args.mode}_d{depth:.3f}.wav")
            y, info = pipeline.process(
                x, sr, separator=separator, **kwargs, depth=depth,
                layer_db=-20.0 if layer_db is None else layer_db,
            )
            _write(outdir / name, y, sr, args.subtype)
            result = verify.score(y, sr, freq=verify_freq, band=verify_band)
            row = {
                "depth": depth, "snr_db": result.snr_db, "mod_index": result.mod_index,
                "lufs": info["output_lufs"], "layer_db": layer_db,
                "true_peak_dbfs": info["output_true_peak_dbfs"],
                "makeup_gain_db": info["makeup_gain_db"], "peak_gain_db": info["peak_gain_db"],
                "total_gain_db": info["total_gain_db"],
                "loudness_target_missed": info["loudness_target_missed"], "file": name,
            }
            writer.writerow({k: _csv_value(row[k]) for k in fields})
            fh.flush()
            rows.append(row)
            lead = f"{layer_db:+.1f}" if layer else f"{depth:.3f}"
            print(f"{lead:>8}  {row['snr_db']:>7.1f}  {row['mod_index']:>9.3f}  "
                  f"{_num(row['lufs'], '.1f'):>7}  "
                  f"{_num(row['true_peak_dbfs'], '.1f') + ' dBTP':>10}  {name}", flush=True)
            if info["loudness_target_missed"]:
                _warn_missed(info, prefix=f"{name}: ")

    print(f"wrote {len(rows)} files and {CSV_NAME} to {outdir}")
    return 0


# ----------------------------------------------------------------------------- helpers


def _process_kwargs(args: argparse.Namespace) -> dict:
    return dict(
        mode=args.mode, freq=args.freq, waveform=args.waveform, duty=args.duty,
        ramp_ms=args.ramp_ms, band=tuple(args.band), stems=args.stems,
        depth_min=args.depth_min, match_loudness=args.match_loudness,
        peak_ceiling=args.peak_ceiling, seed=args.seed,
    )


def _separator(args: argparse.Namespace) -> pipeline.Separator:
    """Demucs separator for stems mode; fails fast if Demucs is not installed."""
    missing = [m for m in ("demucs", "torch") if importlib.util.find_spec(m) is None]
    if missing:
        raise stems.StemsUnavailableError(
            f'stems mode needs Demucs ({", ".join(missing)} not installed). '
            'Install it with: pip install "gamma40[stems]"'
        )
    model, device = args.stems_model, args.device

    def run(x: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        print(f"separating stems with Demucs model {model} on {device} "
              "(this can take a while)...", file=sys.stderr, flush=True)
        return stems.separate(x, sr, model=model, device=device)

    return run


def _separate_once(separator: pipeline.Separator) -> pipeline.Separator:
    """Wrap ``separator`` so it runs once; later calls return the same stems."""
    cache: dict[str, dict[str, np.ndarray]] = {}

    def run(x: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        if "stems" not in cache:
            cache["stems"] = dict(separator(x, sr))
        return cache["stems"]

    return run


def _check_output_format(path: str | os.PathLike, subtype: str) -> None:
    ext = Path(path).suffix.lstrip(".").upper()
    formats = sf.available_formats()
    if ext not in formats:
        raise CliError(f"cannot write {path}: unsupported output extension "
                       f"{'.' + ext.lower() if ext else '(none)'}; use .wav or .flac")
    if subtype.upper() not in sf.available_subtypes() or not sf.check_format(ext, subtype.upper()):
        valid = ", ".join(sorted(sf.available_subtypes(ext)))
        raise CliError(f"--subtype {subtype} cannot be written to a .{ext.lower()} file; "
                       f"choose one of: {valid}")


def _write(path: str | os.PathLike, y: np.ndarray, sr: int, subtype: str) -> None:
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if subtype.upper() not in ("FLOAT", "DOUBLE") and peak > 1.0:
        raise CliError(
            f"cannot write {path}: the output peaks at {20 * np.log10(peak):+.2f} dBFS, above "
            f"what {subtype} can store without clipping; use --peak-ceiling 0 or lower, or "
            "--subtype FLOAT"
        )
    audio_io.write_audio(path, y, sr, subtype=subtype.upper())


def _measure_file(path: str, freq: float, band: tuple[float, float] | None) -> dict:
    x, sr = audio_io.read_audio(path)
    result = verify.score(x, sr, freq=freq, band=band)
    lufs = loudness.integrated_lufs(x, sr)
    tp = loudness.true_peak_dbfs(x, sr)
    return {
        "file": str(path), **result.to_dict(),
        "lufs": float(lufs) if np.isfinite(lufs) else None,
        "true_peak_dbfs": float(tp) if np.isfinite(tp) else None,
    }


def _short_names(a: str, b: str) -> tuple[str, str]:
    """Table labels for two paths: the base names, or the shortest trailing parts that differ.

    ``dir1/x.wav`` and ``dir2/x.wav`` become ``dir1/x.wav`` and ``dir2/x.wav`` even when the
    full paths are long; identical paths are returned as given.
    """
    pa, pb = Path(a).parts, Path(b).parts
    for k in range(1, max(len(pa), len(pb)) + 1):
        ta, tb = str(Path(*pa[-k:])), str(Path(*pb[-k:]))
        if ta != tb:
            return ta, tb
    return str(a), str(b)


def _describe(info: dict) -> str:
    wave = info["waveform"]
    if wave == "square":
        wave += f" (duty {info['duty']:g}, ramp {info['ramp_ms']:g} ms)"
    if info["mode"] == "layer":
        lo, hi = info["band"]
        return (f"layer mode: {lo:g}-{hi:g} Hz noise bed at {info['layer_db']:+g} dB, "
                f"fully modulated at {info['freq']:g} Hz {wave}")
    depth = (f"depth {info['depth_min']:g}-{info['depth']:g} (dynamic)"
             if info["depth_min"] is not None else f"depth {info['depth']:g}")
    where = ""
    if info["mode"] == "band":
        where = f", band {info['band'][0]:g}-{info['band'][1]:g} Hz"
    elif info["mode"] == "stems":
        where = f", stems {','.join(info['stems'])}"
    return f"{info['mode']} mode{where}: {depth} at {info['freq']:g} Hz {wave}"


def _warn_missed(info: dict, prefix: str = "") -> None:
    print(
        f"warning: {prefix}output is {info['loudness_shortfall_db']:.2f} LU quieter than the "
        f"input: peak protection limited the make-up gain to keep the true peak at or below "
        f"{info['peak_ceiling_dbtp']:.1f} dBTP (the input has too little headroom)",
        file=sys.stderr,
    )


def _band(band: Sequence[float] | None) -> tuple[float, float] | None:
    return None if band is None else (float(band[0]), float(band[1]))


def _band_text(band: Sequence[float] | None) -> str:
    return "full band" if band is None else f"band {band[0]:g}-{band[1]:g} Hz"


def _db(v: float) -> str:
    return f"{v:+.2f} dB"


def _lufs(v: float | None) -> str:
    return "-inf LUFS (silent)" if v is None else f"{v:.2f} LUFS"


def _dbtp(v: float | None) -> str:
    return "-inf dBTP (silent)" if v is None else f"{v:.2f} dBTP"


def _num(v: float | None, fmt: str) -> str:
    return "-inf" if v is None else format(v, fmt)


def _csv_value(v: object) -> object:
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return f"{v:.6g}"
    return "" if v is None else v


def _show_warning(message, category, filename, lineno, file=None, line=None) -> None:  # noqa: ANN001
    print(f"warning: {message}", file=sys.stderr)


def _fail(message: str, code: int = 1) -> int:
    print(f"{PROG}: error: {message}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
