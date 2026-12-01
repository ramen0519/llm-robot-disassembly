"""Run the official GNN and DFS on prepared CAD with the selected stability gravity (ASAP by default)."""
import argparse
import functools
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from caseplanner import ASAP_COMMIT
from caseplanner.initial_stability import DEFAULT_TIMEOUT, assess, preflight_stop
from caseplanner.scoring import support_metrics
from caseplanner.gravity import DEFAULT_STABILITY_GRAVITY, gravity_vector, research_physics
from caseplanner.io import location, read, sha, write

# Official epoch-150 parameters from the audited weights-only conversion.
WEIGHTS_SHA256 = '929ced8b6ca1cad9bed24ff26539c814fc3009b27a51a9afca65e127ff8e2a4e'


def chain_summary(tree, stats, parts):
    """Summarize one verified chain; retain the native order when a solution exists."""
    import networkx as nx
    root = tuple(sorted(parts))
    if root not in tree:
        raise ValueError('native tree has no initial assembly')
    if stats['success']:
        nodes = [root]
        for part in stats['sequence']:
            nodes.append(tuple(p for p in nodes[-1] if p != part))
        if len(nodes[-1]) != 1:
            raise ValueError('invalid complete native sequence')
    else:
        feasible = nx.subgraph_view(tree, filter_edge=lambda a, b: tree.edges[a, b]['sim_info']['feasible'])
        routes = nx.single_source_shortest_path(feasible, root)
        nodes = routes[min(routes, key=len)]
    chain = []
    for parent, child in zip(nodes, nodes[1:]):
        info = tree.edges[parent, child]['sim_info']
        part = info['part_move']
        if not info['feasible'] or len(child) + 1 != len(parent) or set(parent) - {part} != set(child):
            raise ValueError('native sequence contains an unverified step')
        chain.append(dict(part=part, before=list(parent), after=list(child),
                          additional_support=list(info['parts_fix'])))
    return dict(status='COMPLETE' if stats['success'] else 'PARTIAL' if chain else 'NO_REMOVAL',
                chain=chain, remaining=list(nodes[-1]), required_removals=len(root)-1,
                accepted_removals=len(chain), **support_metrics(chain))


def main(argv=None, *, live_scene=None, live_folder=None, evidence=None, initial_stability=None, default_gravity=DEFAULT_STABILITY_GRAVITY):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-input', required=True, type=location, help='The project-generated input/ directory.')
    parser.add_argument('--gnn-weights', required=True, type=location)
    parser.add_argument('--asap-root', type=location, default='/opt/asap-research/ASAP')
    parser.add_argument('--run', required=True, type=location)
    parser.add_argument('--base', help='Fixed native part ID.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--budget', type=int, default=16)
    clock = parser.add_mutually_exclusive_group()
    clock.add_argument('--seconds', type=float, default=180, help='Official planner search timeout in seconds.')
    clock.add_argument('--no-time-limit', dest='seconds', action='store_const', const=None, default=argparse.SUPPRESS)
    parser.add_argument('--max-grippers', type=int, default=3)
    parser.add_argument('--max-poses', type=int, default=3)
    parser.add_argument('--stability-gravity', choices=['asap','earth'], default=default_gravity)
    parser.add_argument('--initial-stability-timeout', type=float, default=DEFAULT_TIMEOUT)
    args = parser.parse_args(argv)
    gravity = list(gravity_vector(args.stability_gravity))
    from math import isfinite
    if not isfinite(args.initial_stability_timeout) or args.initial_stability_timeout <= 0:
        parser.error('invalid initial stability timeout')
    if args.seconds is not None and (not isfinite(args.seconds) or args.seconds <= 0):
        parser.error('invalid search duration')
    if min(args.budget, args.max_grippers, args.max_poses) < 1 or not 0 <= args.seed < 2**32:
        parser.error('invalid search budget or seed')
    if str(ROOT).startswith('/mnt/f/disassembly_research/') and Path('/mnt/f/disassembly_research') not in args.run.parents:
        parser.error('this installation stores results on F')
    geometry = read(args.prepared_input/'geometry.json')
    frame = geometry['coordinate_system']
    if frame['length_unit'] != 'mm' or frame['assembly_mm_to_native_cm'] != [
            [.1, 0, 0, 0], [0, .1, 0, 0], [0, 0, .1, 0], [0, 0, 0, 1]]:
        raise ValueError('expected a prepared millimetre assembly with centimetre RedMax meshes')
    parts = read(args.prepared_input/'part_mapping.json')
    native = args.prepared_input/'native'
    if (len(parts) < 2 or any(not key.isascii() or not key.isdigit() for key in parts)
            or set(parts) != {row['part_id'] for row in geometry['parts']}
            or set(read(native/'config.json')) != set(parts)
            or (args.base is not None and args.base not in parts)):
        raise ValueError('inconsistent prepared part IDs or base')
    open_parts = [pid for pid, mapping in parts.items() if mapping.get('native_surface', {}).get('watertight') is False]
    if open_parts:
        from caseplanner.intake import IntakeError
        raise IntakeError('unsupported_surface','공식 GNN에 필요한 닫힌 표면을 확인할 수 없는 부품 ID: ' + ', '.join(open_parts))
    if sha(args.gnn_weights) != WEIGHTS_SHA256 or args.gnn_weights.suffix != '.pt':
        raise ValueError('expected verified official GNN weights')
    git = ['git','--no-optional-locks','-C',str(args.asap_root)]
    if subprocess.check_output(git + ['rev-parse','HEAD'], text=True).strip() != ASAP_COMMIT:
        raise ValueError('unreviewed ASAP revision')
    subprocess.run(git + ['diff','--quiet','HEAD','--'], check=True)
    args.run.mkdir(parents=True, exist_ok=False)
    if initial_stability is None:
        initial_stability = assess(args.prepared_input, args.run, args.asap_root, args.base,
                                   args.stability_gravity, args.initial_stability_timeout)
    if initial_stability['status'] in ('ERROR', 'UNKNOWN'):
        return preflight_stop(args.run, initial_stability)
    sys.path.insert(0, str(args.asap_root))
    import numpy as np
    import torch
    from plan_sequence.generator import learning
    from plan_sequence.planner.dfs import DFSSequencePlanner

    write(args.run/'settings.json', dict(asap=ASAP_COMMIT,generator='learn',planner='dfs',
          weights_sha256=WEIGHTS_SHA256,source_hash=geometry['source_hash'],
          native_config_sha256=sha(native/'config.json'),stability_gravity_cm_s2=gravity,
          arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},api_calls=0))
    # Let the native planner generate its caches in private scratch, preserving the prepared input.
    with tempfile.TemporaryDirectory(prefix='asap_gnn_',dir='/dev/shm') as tmp:
        material = Path(tmp)
        shutil.copyfile(location(native/'config.json'),material/'config.json')
        for key, mapping in parts.items():
            name = key+'.obj'
            shutil.copyfile(location(native/name),material/name)
            if sha(material/name) != mapping['native_mesh_sha256']:
                raise ValueError('prepared mesh changed: '+key)
        assets = args.asap_root/'assets'
        torch.set_num_threads(1)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        from caseplanner.live_view import live_checks
        from contextlib import nullcontext
        with research_physics(assets,args.run,args.stability_gravity), live_checks(live_scene, live_folder), (evidence.observe() if evidence else nullcontext()):
            # Only the constructor loads a checkpoint. Ranking and all DFS code remain native.
            safe_loader = SimpleNamespace(load=functools.partial(torch.load, weights_only=True))
            with patch.object(learning,'curr_dir',str(args.gnn_weights.parent)), \
                    patch.object(learning.LearningBasedGenerator,'model_ckpt',args.gnn_weights.stem), \
                    patch.object(learning,'torch',safe_loader):
                generator = learning.LearningBasedGenerator(str(assets),str(material),base_part=args.base,save_sdf=True)
            planner = DFSSequencePlanner(generator,num_proc=1,save_sdf=True)
            planner.seed(args.seed)
            tree = planner.plan(args.budget,args.max_grippers,max_poses=args.max_poses,pose_reuse=0,
                                early_term=True,timeout=args.seconds,debug=0)
            stats = planner.get_stats(tree)
            if evidence: evidence.capture_tree(tree)
            planner.log(tree,stats,str(args.run/'native'))
    result = chain_summary(tree, stats, parts)
    result.update(physics_backend='redmax', initial_stability=initial_stability, native_stats=stats, rank_source='official_asap_gnn', api_calls=0,
                  stop=stats['stop_msg'], seconds=stats['time'], stability_gravity_cm_s2=gravity)
    write(args.run/'result.json', result)
    print('ASAP GNN:',planner.stop_msg,'evaluations:',planner.n_eval,flush=True)
    if planner.stop_msg in ('exception','interrupt'):
        return 2
    return 0 if stats['success'] else 3


if __name__ == '__main__':
    sys.exit(main())
