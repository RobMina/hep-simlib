"""python -m hepsimlib.capture audit|account|bank|compare|partition|inventory ... (see the package docstring)."""
import argparse
import json
import sys
from pathlib import Path


def audit_main(argv):
    from .audit import audit
    from .tables import read, read_links, require
    p = argparse.ArgumentParser(prog="python -m hepsimlib.capture audit", description="strict capture audit")
    p.add_argument("input", type=Path)
    p.add_argument("--directory", default="capture")
    p.add_argument("--expected-events", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    require(not args.output.exists(), "output already exists; refusing to clobber")
    result = audit(read(args.input, args.directory), args.expected_events,
                   links=read_links(args.input, args.directory))
    result["input"] = args.input.name
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def _write(output, result, allow_nan=True):
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, allow_nan=allow_nan) + "\n"
    output.write_text(text)
    print(text, end="")


def compare_main(argv):
    from . import compare
    from .tables import read, read_links, require
    p = argparse.ArgumentParser(prog="python -m hepsimlib.capture compare",
                                description="reference-versus-candidate capture diagnostics")
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--directory", default="capture")
    p.add_argument("--expected-events", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--exact", action="store_true",
                   help="compare all capture fields exactly, except event timings; process names by class")
    args = p.parse_args(argv)
    for path in (args.reference, args.candidate):
        require(args.output.resolve() != path.resolve() and
                not (args.output.exists() and path.exists() and args.output.samefile(path)),
                "output must differ from both input paths")
    comparison = compare.compare_exact if args.exact else compare.compare
    result = comparison(read(args.reference, args.directory), read(args.candidate, args.directory),
                        args.expected_events)
    if args.exact:
        result.update(compare.compare_links(read_links(args.reference, args.directory),
                                            read_links(args.candidate, args.directory)))
    result.update(reference=args.reference.name, candidate=args.candidate.name)
    _write(args.output, result)


def partition_main(argv):
    from .partition import FACES, report
    from .tables import read, read_links, require
    p = argparse.ArgumentParser(prog="python -m hepsimlib.capture partition", description="neighbour-partition check")
    p.add_argument("input", type=Path)
    p.add_argument("--directory", default="capture")
    p.add_argument("--expected-events", type=int, required=True)
    p.add_argument("--neighbour", default="NeighbourEnvelope")
    p.add_argument("--face", default="+x", choices=sorted(FACES))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    require(not args.output.exists(), "output already exists; refusing to clobber")
    result = report(read(args.input, args.directory), read_links(args.input, args.directory), args.expected_events,
                    neighbour=args.neighbour, face=args.face)
    result["input"] = args.input.name
    _write(args.output, result)


def inventory_main(argv):
    from .inventory import report
    from .tables import read
    p = argparse.ArgumentParser(prog="python -m hepsimlib.capture inventory",
                                description="geometry inventory and primary traversal diagnostics")
    p.add_argument("input", type=Path)
    p.add_argument("--directory", default="capture")
    p.add_argument("--expected-events", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    result = report(read(args.input, args.directory), args.expected_events)
    result["input"] = args.input.name
    _write(args.output, result, allow_nan=False)


COMMANDS = {"audit": audit_main, "compare": compare_main, "partition": partition_main, "inventory": inventory_main}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in (*COMMANDS, "account", "bank"):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    command, rest = argv[0], argv[1:]
    if command in COMMANDS:
        COMMANDS[command](rest)
    elif command == "account":
        from .accounting import main as account
        account(rest)
    else:
        from .bank import main as bank
        bank(rest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
