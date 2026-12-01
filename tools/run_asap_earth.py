"""Compatibility entry for historical GNN runs that explicitly use Earth gravity."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.run_asap_gnn import ASAP_COMMIT, WEIGHTS_SHA256, chain_summary, main as run_gnn


def main(argv=None, **kwargs):
    return run_gnn(argv, default_gravity='earth', **kwargs)


if __name__ == '__main__':
    sys.exit(main())
