"""Run the current Astra, ASAP GNN, or offline disassembly profile."""
import os
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if any(value == '--run-dir' or value.startswith('--run-dir=') for value in args):
        print("The old --run-dir profile was retired. Use --run with a new output directory.", file=sys.stderr)
        return 2
    if os.name == 'nt':
        from astra_cases_windows import main as windows_main
        return windows_main(['--', *args])
    from run_disassembly import main as run
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
