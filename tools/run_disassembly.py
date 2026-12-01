"""Default T0–T5 entry point. Preparations and paid execution are separate modes."""
import argparse
import math
from decimal import Decimal
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from caseplanner import CASE_COLLECTION
from caseplanner.gravity import DEFAULT_STABILITY_GRAVITY
from caseplanner.initial_stability import DEFAULT_TIMEOUT, assess, preflight_stop
from caseplanner.io import location, read, write


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True)
    p.add_argument('--assembly',help='Optional display label; defaults to the input filename.')
    p.add_argument('--max-planning-parts',type=int,default=128)
    p.add_argument('--input-scope',choices=['whole','repeated-module'],default='whole')
    p.add_argument('--run',required=True)
    p.add_argument('--unit',choices=['mm','cm','m','inch'])
    p.add_argument('--assembled-obj',action='store_true')
    p.add_argument('--base')
    p.add_argument('--live-view', action='store_true', help='Publish sampled RedMax poses for the desktop viewer.')
    # Legacy batch commands may still specify the retired static-contact flag.
    p.add_argument('--initial-contacts', choices=['auto','off','required'], help=argparse.SUPPRESS)
    p.add_argument('--physics-backend', choices=['redmax'], default='redmax', help=argparse.SUPPRESS)
    p.add_argument('--initial-stability-timeout', type=float, default=DEFAULT_TIMEOUT,
                   help='Separate wall-time budget in seconds for the automatic intact RedMax test.')
    p.add_argument('--stability-gravity', choices=['asap', 'earth'], default=DEFAULT_STABILITY_GRAVITY,
                   help='Residual gravity in cm/s^2: official ASAP -9.8 (default), or Earth -980.665.')
    p.add_argument('--mode',choices=['astra','gnn','fixture','prepare'],default='astra')
    p.add_argument('--gnn-weights', default='/mnt/c/dev/disassembly_codex_ready_v2/runs/asap_gnn_audit_20261021/weights_only_model.pt',
                   help='Audited official weights for the local GNN mode.')
    p.add_argument('--asap-root',default='/opt/asap-research/ASAP')
    p.add_argument('--store', default=str(ROOT / '.cases' / CASE_COLLECTION),
                   help='Case database for the current collection; defaults to the fresh research store.')
    p.add_argument('--vision',default=str(ROOT/'.runtime/vision'))
    p.add_argument('--config',default=str(ROOT/'configs/astra_cases_v1.json'))
    p.add_argument('--exclude-family',action='append',default=[])
    p.add_argument('--family',help='Optional dataset family; source lineage is also recorded.')
    p.add_argument('--evaluation',action='store_true')
    p.add_argument('--memory-off',action='store_true')
    p.add_argument('--frozen-index',help='reuse a previously recorded eligible index for paired evaluations')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--max-attempts',type=int,default=16)
    p.add_argument('--max-path',type=int,default=96)
    p.add_argument('--max-stability',type=int,default=64)
    p.add_argument('--max-poses',type=int,default=3)
    p.add_argument('--max-grippers',type=int,default=3)
    clock = p.add_mutually_exclusive_group()
    clock.add_argument('--seconds', type=float, default=180)
    clock.add_argument('--no-time-limit', dest='seconds', action='store_const', const=None,
                       default=argparse.SUPPRESS, help='No overall search deadline; check and API budgets still apply.')
    p.add_argument('--reuse-astra-ranks',help='Replay a completed real rank prefix only when the input, physics and failure feedback match.')
    p.add_argument('--max-calls',type=int,default=0)
    p.add_argument('--max-usd',default='0')
    p.add_argument('--rank-policy', choices=['on-failure', 'every-state'], default='on-failure',
                   help='Keep the plan after verified removals, or ask for a ranking at every DFS state.')
    p.add_argument('--record-image-embeddings', action='store_true',
                   help='Also archive legacy DINO features. Default lesson retrieval uses measured part relations.')
    p.add_argument('--no-guidance-generation', action='store_true',
                   help='Record verified recoveries without paying for new guidance (e.g. paired evaluations).')
    p.add_argument('--rank-attempts',type=int,choices=[1,2],
                   help='Maximum model responses per ranking, including a contract correction.')
    p.add_argument('--proximity-mm',type=float,default=.1)
    p.add_argument('--fixture-order',nargs='*',default=[])
    return p


def main(argv=None, *, test_transport=None):
    args=parser().parse_args(argv)
    if args.rank_attempts is None:
        args.rank_attempts = 1 if args.rank_policy == 'on-failure' else 2
    for key in ('input','run','asap_root','store','vision','config'):
        setattr(args,key,location(getattr(args,key)))
    args.assembly=args.assembly or (args.input.name if args.input.is_dir() else args.input.stem)
    args.family=args.family or args.assembly
    if args.max_planning_parts<2: raise ValueError('planning occurrence limit must be at least two')
    args.store = args.store / (args.stability_gravity + '_gravity')
    if not math.isfinite(args.initial_stability_timeout) or args.initial_stability_timeout <= 0:
        raise ValueError('initial stability timeout must be finite and positive')
    if args.reuse_astra_ranks:
        if args.mode!='astra' or test_transport is not None: raise ValueError('rank continuation requires real Astra mode')
        args.reuse_astra_ranks=location(args.reuse_astra_ranks)
    if args.frozen_index: args.frozen_index=location(args.frozen_index)
    if str(ROOT).startswith('/mnt/f/disassembly_research/'):
        for target in (args.run,args.store):
            if Path('/mnt/f/disassembly_research') not in target.parents:
                raise ValueError('this installation stores runs and case libraries on F')
    if args.mode=='astra' and (args.max_calls<1 or not Decimal(args.max_usd).is_finite() or Decimal(args.max_usd)<=0):
        raise ValueError('live Astra requires explicit positive call and cost caps')
    if args.mode!='fixture' and args.fixture_order:
        raise ValueError('fixture order only allowed in fixture mode')
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        raise ValueError('use positive seconds or --no-time-limit')
    if min(args.max_attempts,args.max_path,args.max_stability,args.max_poses,args.max_grippers)<=0:
        raise ValueError('budgets must be positive')
    args.run.mkdir(parents=True,exist_ok=False)
    import time
    from caseplanner.io import sha
    import subprocess
    tracked=[ROOT/'tools/run_disassembly.py',ROOT/'tools/run_sequence_native_experiment.py',args.config]
    if args.mode == 'gnn':
        tracked.append(ROOT/'tools/run_asap_gnn.py')
    tracked+=sorted((ROOT/'caseplanner').glob('*.py'))+[ROOT/'caseplanner/raster.c']
    head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    write(args.run/'code_versions.json',dict(base_commit=head,files={str(p.relative_to(ROOT)) if ROOT in p.parents else p.name:sha(p) for p in tracked}))
    from caseplanner.memory import Library, case_domain
    library=None
    if args.mode not in ('prepare','gnn'):
        excluded=set(args.exclude_family)|({args.family} if args.evaluation else set())
        if test_transport is not None:
            if args.mode!='astra': raise ValueError('test transport is a Responses contract double')
            args.store=args.store/'offline_provider_test_only'
        domain=case_domain(args.physics_backend, args.stability_gravity, offline=test_transport is not None)
        library=Library(args.store,excluded,not args.memory_off,args.frozen_index,
                        domain=domain,
                        excluded_source=sha(args.input) if args.evaluation and args.input.is_file() else None)
        snapshot = library.snapshot()
        snapshot.update(exclude_families=sorted(excluded), evaluation=args.evaluation, memory_off=args.memory_off)
        write(args.run/'frozen_index.json', snapshot)
    start=time.monotonic()
    write(args.run/'settings.json',{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    phase='input'
    from caseplanner.intake import IntakeError, stage_result
    try:
        from caseplanner.geometry import prepare
        from caseplanner.images import Scene, CAMERA
        geom=prepare(args.input,args.run/'input',args.assembly,args.unit,args.assembled_obj,args.proximity_mm,
                     max_parts=args.max_planning_parts,scope=args.input_scope)
        scene=Scene(args.run/'input')
        aliases={p['source_part_id']:p['part_id'] for p in geom['parts']}
        if args.base is not None: args.base=aliases.get(args.base,args.base)
        if args.fixture_order: args.fixture_order=[aliases.get(p,p) for p in args.fixture_order]
        if args.base is not None and args.base not in scene.meshes:
            raise ValueError('fixed base missing')
        scene.render(scene.assembled,args.run/'input/top.png')
        scene.render(scene.assembled,args.run/'input/oblique.png',direction=(1,1,1))
        write(args.run/'input/views.json',dict(camera=CAMERA,frame='CAD assembly',top=[0,0,1],oblique=[1,1,1],
            projection='orthographic',sources='placed source meshes',prepare_seconds=time.monotonic()-start))
        phase='initial_stability'
        initial = assess(args.run/'input', args.run/'input', args.asap_root, args.base,
                         args.stability_gravity, args.initial_stability_timeout)
        print('Intact RedMax:', initial['status'], initial['reason'], flush=True)
        if initial['status'] == 'ERROR' or (initial['status'] == 'UNKNOWN' and args.mode != 'prepare'):
            return preflight_stop(args.run, initial)
        if args.mode=='prepare':
            write(args.run/'result.json',dict(status='PREPARED',parts=len(geom['parts']),api=0,
                  physics_backend='redmax', initial_stability=initial, removal_attempts=0,
                  physics=1 if initial['measured_steps'] is not None else None))
            return 0
        phase='runtime'
        if args.mode == 'gnn':
            from tools.run_asap_gnn import main as run_gnn
            dest = args.run/'gnn'
            options = ['--prepared-input', str(args.run/'input'), '--run', str(dest),
                       '--asap-root', str(args.asap_root), '--gnn-weights', args.gnn_weights,
                       '--budget', str(args.max_attempts), '--seed', str(args.seed),
                       '--max-grippers', str(args.max_grippers), '--max-poses', str(args.max_poses),
                       '--stability-gravity', args.stability_gravity]
            options += ['--no-time-limit'] if args.seconds is None else ['--seconds', str(args.seconds)]
            if args.base is not None:
                options += ['--base', args.base]
            from caseplanner.native_evidence import GnnEvidence
            evidence=GnnEvidence(args,scene)
            code = run_gnn(options, live_scene=scene if args.live_view else None, live_folder=args.run/'live',evidence=evidence, initial_stability=initial)
            evidence.finish(read(dest/'result.json'))
            return code
        from caseplanner.run import execute
        return execute(args,scene,library,test_transport)
    except IntakeError as exc:
        stage_result(args.run,exc.category,str(exc),'verifier_preflight' if exc.category=='unsupported_surface' else phase)
        return 3 if exc.category=='scale_budget' else 2
    except Exception as exc:
        import traceback
        stage_result(args.run,'conversion_error' if phase=='input' else 'execution_error',str(exc),phase,status='ERROR')
        write(args.run/'error.json',dict(status='ERROR',stage=phase,outcome='input_invalid' if phase=='input' and isinstance(exc,(ValueError,FileNotFoundError,KeyError)) else 'execution_error',kind=type(exc).__name__,detail=str(exc),trace=traceback.format_exc()))
        raise
if __name__=='__main__':
    sys.exit(main())
