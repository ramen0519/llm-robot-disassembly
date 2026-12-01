"""Wire the current candidate generator to the official serial DFS and both verifiers."""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from unittest.mock import patch
import numpy as np
from .astra import Astra,Fixture,ModelError
from .io import append,digest,read,sha,write
from .memory import Encoder,Incidents,Library,PAIRS,case_domain,validate_guidance
from .observe import Limit, Observer, summarize_part_ids, summarize_failed_search
from .relation_lessons import DELIVERY, make_lesson
from .relations import Geometry, METHOD, compact_query
from .scoring import support_metrics
from .gravity import DEFAULT_STABILITY_GRAVITY, GravityError, gravity_vector, research_physics


def jsonable(obj):
    return json.loads(json.dumps(obj,default=lambda value:value.tolist(),allow_nan=False))


@dataclass(frozen=True)
class RankedPlan:
    parts: tuple
    state_id: str
    response_id: Optional[str]

    def eligible(self, valid):
        ids = set(valid)
        order = [part for part in self.parts if part in ids]
        if len(order) != len(valid) or set(order) != ids:
            raise ValueError('retained order does not cover the current candidates')
        return order


class Session:
    def __init__(self,args,scene,observer,model,library,physics_id):
        self.args,self.scene,self.obs,self.model,self.library=args,scene,observer,model,library
        self.run=args.run
        import uuid
        self.id=args.run.name+'-'+uuid.uuid4().hex[:16]
        self.encoder=Encoder(args.vision)
        self.settings=physics_id
        self.inc=Incidents(self.id,physics_id)
        self.attempts=[]
        self.active=[]
        self.chains={}
        self.best=[]
        self.failure=None
        self.pending=[]
        self.last_feedback={}
        self.embeddings={}
        self.relation_geometry=None
        self.lookups=[]
        self.registrations=[]
        self.selections=[]
        # Older saved namespaces predate the CLI option and used a new rank at each state.
        self.rank_policy = getattr(args, 'rank_policy', 'every-state')
        self.plans = {}
        self.tree=None
        self.root=digest([self.id,sorted(scene.meshes),physics_id])
        self.chains[self.root]=[]
        self.active=[(tuple(sorted(scene.meshes)),self.root)]
        self.selected=self.root
        initial_parts=tuple(sorted(scene.meshes))
        self.terminal={initial_parts:self.root} if len(initial_parts)==2 else {}

    def event(self,kind,**data):
        append(self.run/'events.jsonl',dict(kind=kind,run_id=self.id,**jsonable(data)))

    def initial_relations(self):
        if self.relation_geometry is None:
            self.relation_geometry = Geometry.from_input(self.scene, self.run/'input')
        return self.relation_geometry

    def close_target(self):
        if not self.pending: return
        pending,self.pending=self.pending,[]
        if self.failure or time.monotonic() >= self.obs.deadline:
            self.event('subsearch_interrupted',attempts=[a['id'] for a in pending])
            return
        last=pending[-1]
        # Greedy support search can itself expire between two physics calls.
        # Only the last failed detector may describe its own snapshot.
        checks_by_pose = [[self.obs.checks[int(ref.split('_')[1])-1] for ref in attempt['checks']]
                         for attempt in pending]
        recs = checks_by_pose[-1]
        stage='stability' if last['raw']['action'] is not None else 'path'
        rec=recs[-1] if recs and recs[-1]['stage']==stage and recs[-1].get('passed') is False else None
        measured = summarize_failed_search(checks_by_pose)
        measured['last_check_id'] = rec['id'] if rec else None
        if stage == 'stability' and rec and rec.get('fixed') is not None:
            measured['last_additional_support_count'] = len(set(rec['fixed']) - {self.args.base, last['part']})
        obs=dict(stage=stage,outcome=rec['outcome'] if rec else 'unknown',target_part=last['part'],
                 evidence=rec.get('evidence') if rec else None,check_id=measured['last_check_id'],
                 observed_search=measured)
        e=self.inc.failed(last['parent_uid'],last['part'],obs,[a['id'] for a in pending])
        e.setdefault('failure_attempt_index',int(last['id'].split('_')[1]))
        e.setdefault('failed_check_refs',[]).extend('checks/'+k+'.json' for a in pending for k in a['checks'])
        hits=[]
        representative = e['representative'] is obs
        if (representative or stage == 'path') and rec and rec.get('endpoint') and (stage,obs['outcome']) in PAIRS:
            poses=rec['endpoint']
            p=last['part']
            prior=next((s for s in reversed(recs) if s['stage']=='path' and s.get('first')),None)
            neighbours=[]
            try:
                neighbours = self.neighbours(p,poses,prior)
                if stage == 'path' and p in poses:
                    obs['endpoint_neighbour_ids'] = sorted(neighbours)
                    measured['endpoint_neighbours'] = dict(summarize_part_ids(neighbours),
                                                           threshold_mm=self.args.proximity_mm)
            except Exception as error:
                self.event('endpoint_neighbours_unavailable',incident=e['id'],error=str(error))
            if representative:
                related=set((obs['evidence'] or {}).get('returned_part_ids',[])) | set(neighbours)
                obs.update(related=sorted(related),representative_attempt=last['id'])
                try:
                    anchor=None
                    if p not in poses and prior:
                        xyz=self.scene.world({p:prior['first'][p]})[p]
                        anchor=((xyz.min(axis=0)+xyz.max(axis=0))/2).tolist()
                    png='checks/'+rec['id']+'_target.png'
                    self.scene.render(poses,self.run/png,target=p,related=related,anchor=anchor)
                    obs.update(png=png,png_sha256=sha(self.run/png),present=sorted(poses),target_anchor_cm=anchor)
                    if getattr(self.args,'record_image_embeddings',False):
                        vec=self.encoder.encode(self.run/png)
                        vector='checks/'+rec['id']+'_embedding.npy'
                        np.save(self.run/vector,vec,allow_pickle=False)
                        self.embeddings[e['id']]=dict(png=png,png_sha256=sha(self.run/png),vector=vector,
                            vector_sha256=sha(self.run/vector),version=self.encoder.version,encoder=self.encoder.meta)
                except Exception as error:
                    self.event('failure_media_unavailable',incident=e['id'],error=str(error))
        # Each replan uses the current failed check. A repeated incident keeps its first observation for learning.
        query = None
        lookup_status = 'no_measured_relation'
        if (stage,obs['outcome']) in PAIRS:
            try:
                query = self.initial_relations().failure(obs, last['before'])
                if query:
                    obs['initial_cad_relation'] = compact_query(query)
                    hits = self.library.search_relations(query)
                    lookup_status = 'matched' if hits else 'no_eligible_match'
            except (OSError, KeyError, ValueError) as error:
                lookup_status = 'relation_data_error'
                self.event('relation_query_error',incident=e['id'],error=str(error))
        self.lookups.append(dict(incident=e['id'],check_id=obs['check_id'],method=METHOD,status=lookup_status,
                                 index=self.library.index,relation_index=getattr(self.library,'relation_index',None),
                                 delivery_format=DELIVERY,
                                 failure_relation=query,hit_ids=[h['case_id'] for h in hits],hits=hits))
        self.last_feedback[last['parent_uid']]=(obs,hits)
        self.event('target_exhausted',incident=e['id'],representative=e['representative'],attempt_ids=e['failures'][-1],lookup=self.lookups[-1])

    def neighbours(self,p,poses,prior):
        import fcl
        from .geometry import collision_mesh
        subset=dict(poses)
        if p not in subset:
            if not prior: return []
            subset[p]=prior['first'][p]
        world=self.scene.world(subset)
        objs={k:collision_mesh(v,self.scene.meshes[k][1]) for k,v in world.items()}
        found=[]
        for k in objs:
            if k==p: continue
            dist=fcl.distance(objs[p],objs[k],fcl.DistanceRequest(),fcl.DistanceResult())
            if 0<=dist<=self.args.proximity_mm/10 or fcl.collide(objs[p],objs[k],fcl.CollisionRequest(),fcl.CollisionResult()):
                found.append(k)
        return found

    def select(self,planner,tree,parts):
        self.tree=tree
        path=[tuple(x) for x in planner.G_path]
        while len(self.active)>len(path): self.active.pop()
        if [n for n,uid in self.active]!=path:
            raise RuntimeError('native DFS lineage mismatch')
        self.selected=self.active[-1][1]
        self.inc.leave({uid for _,uid in self.active})
        if tuple(parts)!=self.active[-1][0]: raise RuntimeError('selected node mismatch')

    def rank(self,parts):
        try: self.obs.check()
        except Limit as exc:
            self.failure=str(exc)
            raise
        valid=sorted(p for p in parts if p!=self.args.base and not self.tree.has_edge(tuple(parts),tuple(q for q in parts if q!=p)))
        if not valid: raise RuntimeError('exhausted DFS node')
        chain=self.chains[self.selected]
        measured = support_metrics(chain)
        last_transition = None
        if chain:
            last_transition = dict(part_id=chain[-1]['part'], result='PASS',
                                   additional_support_count=measured['support_steps'][-1])
        state = dict(state_id=self.selected, remaining_parts=parts, removed_parts=[s['part'] for s in chain],
                     fixed_base=self.args.base, last_transition=last_transition,
                     max_additional_support=measured['max_additional_support'],
                     cumulative_additional_support=measured['cumulative_additional_support'])
        reuse_enabled = self.rank_policy == 'on-failure'
        plan = self.plans.get(self.selected)
        feedback, hits = self.last_feedback.get(self.selected, (None, []))
        fb = None if feedback is None else dict(
            target_part=feedback['target_part'], result=feedback['stage']+'/'+feedback['outcome'],
            evidence=feedback['evidence'])
        if feedback is not None and 'observed_search' in feedback:
            fb['observed_search'] = feedback['observed_search']
        if feedback is not None and 'initial_cad_relation' in feedback:
            fb['initial_cad_relation'] = feedback['initial_cad_relation']
        elapsed = 0.0
        if reuse_enabled and plan is not None and feedback is None:
            ranking = plan.eligible(valid)
            used, response_id = [], None
            reason, source = 'reuse', 'retained_order'
        else:
            source = self.model.provider
            reason = 'every_state' if self.selections else 'initial'
            if feedback is not None:
                reason = 'target_exhausted'
            started = time.monotonic()
            try:
                ranking, used = self.model.rank(state, valid, fb, hits)
                if getattr(self.model,'last_rank_replayed',False) is True: source='stored_astra_response'
                if len(ranking) != len(valid) or set(ranking) != set(valid):
                    raise ValueError('model order does not cover the current candidates exactly once')
            except Exception as error:
                self.failure = 'model_error: ' + str(error)
                raise
            elapsed = time.monotonic() - started
            response_id = getattr(self.model, 'last_response', None)
            if reuse_enabled:
                all_parts = tuple(ranking)
                if plan is not None:
                    # Reorder eligible slots only. A part tried here becomes eligible again
                    # after a different removal, at its position in the inherited plan.
                    plan.eligible(valid)
                    eligible = set(valid)
                    revised = iter(ranking)
                    all_parts = tuple(next(revised) if p in eligible else p for p in plan.parts)
                plan = RankedPlan(all_parts, self.selected, response_id)
                self.plans[self.selected] = plan
            self.last_feedback.pop(self.selected, None)
        row=dict(state=state,eligible=valid,ranking=ranking,feedback=fb,offered=[h['case_id'] for h in hits],applied=used,
                 model_response=response_id,index=self.library.index,source=source,reason=reason,
                 plan_state=plan.state_id if plan is not None else self.selected,
                 plan_response=plan.response_id if plan is not None else response_id,
                 model_rank_seconds=elapsed)
        self.selections.append(row)
        self.event('rank',**row)
        return ranking

    def simulate(self,original,planner,p,rest,removed,pose,**opts):
        self.obs.check()
        if len(self.attempts)>=self.args.max_attempts: raise Limit('composite_limit')
        before=sorted(rest+[p])
        parent=self.selected if len(before)>2 else self.terminal[tuple(before)]
        if self.pending and (self.pending[-1]['parent_uid'],self.pending[-1]['part'])!=(parent,p):
            self.close_target()
        if len(before)>2 and self.chains[parent] and self.chains[parent][-1]['after']!=before:
            raise RuntimeError('attempt lineage mismatch')
        a=dict(id='attempt_%04d'%(len(self.attempts)+1),part=p,parent_uid=parent,before=before,after=list(rest),
               pose=None if pose is None else np.asarray(pose).tolist(),checks=[],accepted=False,
               chooser='ASAP terminal mass/base' if len(before)==2 else self.selections[-1]['source'])
        self.attempts.append(a)
        self.obs.active=a
        self.event('attempt_start',attempt=a['id'],part=p,parent=parent)
        try:
            result=original(planner,p,rest,removed,pose,**opts)
            a['raw']=jsonable(result)
            self.obs.check()  # A late PASS is never submitted to the native tree.
            if not result['feasible']: self.pending.append(a)
            else: self.pending=[]
            return result
        except Exception as exc:
            reason=str(exc) if isinstance(exc,Limit) else 'native_exception: '+type(exc).__name__+': '+str(exc)
            self.failure=self.failure or reason
            raise
        finally:
            self.event('attempt_return',attempt=a)

    def accept(self,parent,child,info):
        a=self.obs.active
        if not info['feasible']: return
        if a['accepted'] or a['before']!=list(parent) or a['after']!=list(child) or a['part']!=info['part_move']:
            raise RuntimeError('transition did not match actual native update')
        parent_uid=a['parent_uid']
        uid=digest([parent_uid,a['id'],list(child)])
        checkrows=[self.obs.checks[int(k.split('_')[1])-1] for k in a['checks']]
        chosen=[r for r in checkrows if r['stage']=='path' and r['passed'] and r['direction']==a['raw']['action']]
        support=[r['id'] for r in checkrows if r['stage']=='stability' and r['passed']]
        if not chosen or not support: raise RuntimeError('missing actual path/stability evidence')
        a['accepted']=True
        step=dict(parent_uid=parent_uid,child_uid=uid,part=a['part'],before=list(parent),after=list(child),accepted=True,
            physics_pass=True,attempt=a['id'],chosen_by=a['chooser'],pose=a['pose'],direction=a['raw']['action'],attempt_index=len(self.attempts),
            fixed_base=self.args.base,additional_support=a['raw']['parts_fix'],path_check=chosen[0]['id'],
            path=chosen[0]['trajectory'],stability_checks=support,check_evidence=['checks/'+s+'.json' for s in a['checks']])
        chain=self.chains[parent_uid]+[step]
        self.chains[uid]=chain
        if parent_uid in self.plans:
            self.plans[uid] = self.plans[parent_uid]
        if len(chain)>len(self.best): self.best=chain
        if len(child)>2: self.active.append((tuple(child),uid))
        if len(child)==2: self.terminal[tuple(child)]=uid
        self.event('accepted',transition=step)
        for event in self.inc.accepted(chain): self.learn(event)

    def learn(self,e):
        geom={p['part_id']:p for p in self.scene.geom['parts']}
        failure=e['representative']
        present_at_failure = set(e['chain'][0]['before'])
        facts={'failure':dict(stage=failure['stage'],outcome=failure['outcome'],evidence=failure['evidence'],
               check=failure['check_id'],target_geometry=geom[e['target']],conditions=dict(verifier_sha=self.settings,
               max_seconds=self.args.seconds,max_grippers=self.args.max_grippers,max_poses=self.args.max_poses,
               fixed_base=self.args.base,path='single force direction per trial',verifier_backend=getattr(self.args,'physics_backend','redmax')),
               near_frame='initial CAD placement, restricted to parts present at the failure',
               near=[p for p in self.scene.geom['nearby_relations']
                     if e['target'] in p['parts'] and present_at_failure.issuperset(p['parts'])])}
        for step in e['chain']:
            facts[step['attempt']]=dict(part=step['part'],geometry=geom[step['part']],path=step['path_check'],
                                        stability=step['stability_checks'],accepted=True,before=step['before'],after=step['after'],
                                        additional_support_count=len(step['additional_support']))
        e['guidance_provider']=self.model.provider
        outcome=dict(incident=e['id'],state='resolved',case_id=None,provider=self.model.provider)
        if getattr(self.args, 'no_guidance_generation', False):
            e['guidance_provider'] = None
            outcome.update(provider=None, guidance_status='disabled_for_run')
            self.registrations.append(outcome)
            self.event('local_resolution', facts=facts, **outcome)
            return
        try:
            geometry = self.initial_relations()
            query = geometry.failure(failure, present_at_failure)
            if not query or len(e['chain']) < 2:
                outcome['guidance_status'] = 'insufficient_observed_relation_or_intervening_step'
            else:
                facts['failure']['initial_cad_relation'] = compact_query(query)
                roles = {n['part']['part_id'] for n in query['neighbours']}
                for step in e['chain'][:-1]:
                    pair = geometry.pair(e['target'],step['part'])
                    facts[step['attempt']].update(observed_role=step['part'] in roles, initial_pair=dict(
                        spread_ratio=pair['part']['spread_ratio'],center_distance_scaled=pair['center_distance_scaled'],
                        surface_gap_mm=pair['surface_gap_mm'],radius_ratio=pair['radius_ratio'],
                        axis_alignment=pair['axis_alignment']))
                reply=self.model.guidance(e,facts)
                outcome['guidance']=reply
                if validate_guidance(reply,facts) and not self.args.evaluation and self.args.mode=='astra':
                    lesson = make_lesson(e,reply,query,geometry,facts)
                    if lesson:
                        outcome['case_id']=self.library.register(e,reply,facts,self.args.family,self.run,
                                                                 self.embeddings.get(e['id']),lesson)
                    else:
                        outcome['guidance_status']='missing_verified_relation_or_citation'
        except Exception as exc:
            outcome['guidance_error']=str(exc)
        self.registrations.append(outcome)
        self.event('local_resolution',facts=facts,**outcome)


def execute(args,scene,library=None,test_transport=None):
    profile = getattr(args, 'stability_gravity', DEFAULT_STABILITY_GRAVITY)
    sys.path.insert(0,str(args.asap_root))
    from plan_sequence import physics_planner as ph
    from plan_sequence.planner.dfs import DFSSequencePlanner
    from plan_sequence.planner.base import SequencePlanner
    from plan_sequence.generator.base import Generator
    from .deliver import finalize
    physics_files=['plan_sequence/physics_planner.py','plan_sequence/feasibility_check.py',
        'plan_sequence/planner/dfs.py','plan_sequence/planner/base.py','plan_sequence/sim_string.py']
    from . import ASAP_COMMIT
    commit=subprocess.check_output(['git','-C',str(args.asap_root),'rev-parse','HEAD'],text=True).strip()
    if commit!=ASAP_COMMIT: raise ValueError('unreviewed ASAP revision')
    subprocess.run(['git','-C',str(args.asap_root),'diff','--exit-code','HEAD','--']+physics_files,check=True)
    settings=dict(asap=commit,source={p:sha(args.asap_root/p) for p in physics_files},
        max_grippers=args.max_grippers,max_poses=args.max_poses,base=args.base,pose_reuse=0,
        path='six separate constant-force candidates',support='original serial greedy',native_unit='cm',pose_solver='native',
        seed=args.seed,composite_limit=args.max_attempts,path_limit=args.max_path,stability_limit=args.max_stability,
        elapsed_limit=args.seconds,python=platform.python_version())
    settings['stability_gravity_cm_s2'] = list(gravity_vector(profile))
    import redmax_py
    settings['redmax_sha256']=sha(redmax_py.__file__)
    obs=Observer(args.run,args,ph)
    write(args.run/'physics.json',settings)
    if library is None:
        domain=case_domain(getattr(args, 'physics_backend', 'redmax'), profile, offline=test_transport is not None)
        library=Library(args.store,set(args.exclude_family)|({args.family} if args.evaluation else set()),
                        not args.memory_off,domain=domain)
    model=(Astra(args.run,scene.geom,read(args.config),args.max_calls,args.max_usd,args.rank_attempts,**({'transport':test_transport} if test_transport is not None else {}))
           if args.mode=='astra' else Fixture(args.fixture_order))
    if getattr(args,'reuse_astra_ranks',None):
        from .astra_prefix import RankPrefix
        model.prefix=RankPrefix(args.reuse_astra_ranks,args.run)
    session=Session(args,scene,obs,model,library,digest(settings))
    original=SequencePlanner._simulate
    original_update=SequencePlanner._update_tree
    class Ranked(Generator):
        def generate_candidate_part(self,assembled_parts): return session.rank(assembled_parts)
    class ObservedDFS(DFSSequencePlanner):
        def _select_node(self,tree):
            if time.monotonic()>=obs.deadline:
                session.failure='wall_time'
                raise Limit('wall_time')
            session.close_target()
            # Native DFS counts fixed base as a possible edge; it never is. Pop exhausted
            # non-root frames with no eligible child before delegating normal DFS selection.
            while len(self.G_path)>1:
                parts=self.G_path[-1]
                if any(p!=args.base and not tree.has_edge(tuple(parts),tuple(x for x in parts if x!=p)) for p in parts): break
                self.G_path.pop()
            selected=super()._select_node(tree)
            session.select(self,tree,selected)
            return selected
        def _simulate(self,part_move,parts_rest,parts_removed,pose,**kw):
            try: return session.simulate(original,self,part_move,parts_rest,parts_removed,pose,**kw)
            except Exception as exc:
                reason=str(exc) if isinstance(exc,Limit) else 'native_exception: '+type(exc).__name__+': '+str(exc)
                session.failure=session.failure or reason
                raise
        def _expand_leaf(self,*par,**kw):
            session.close_target()
            return super()._expand_leaf(*par,**kw)
    def update(planner,tree,parent,child,n_eval,sim_info):
        obs.check()
        original_update(planner,tree,parent,child,n_eval,sim_info)
        session.accept(parent,child,sim_info)
    # DrvFS flushes small native SDF writes very slowly. Stage exactly the verified input
    # bytes in Linux volatile memory for RedMax. Persistent artifacts always stay in the run.
    import tempfile
    import shutil
    scratch=tempfile.TemporaryDirectory(prefix='asap_cases_',dir='/dev/shm')
    material=Path(scratch.name)
    copied={}
    for path in sorted((args.run/'input/native').iterdir()):
        if path.suffix.lower() not in ('.obj','.json'): continue
        shutil.copyfile(path,material/path.name)
        copied[path.name]=sha(material/path.name)
        if copied[path.name]!=sha(path): raise ValueError('native input copy mismatch')
    write(args.run/'native_input.json',dict(sha256=copied,cache='run-private Linux RAM SDF, released after planning'))
    gen=Ranked(str(args.asap_root/'assets'),str(material),base_part=args.base,save_sdf=True)
    started=time.monotonic()
    try:
        planner=ObservedDFS(gen,num_proc=1,save_sdf=True)
        planner.seed(args.seed)
        deadline = None if args.seconds is None else started + args.seconds
        obs.deadline = float('inf') if deadline is None else deadline
        model.deadline = deadline
        if time.monotonic()>=obs.deadline: raise Limit('initialization_time_limit')
        from .live_view import live_checks
        preview = live_checks(scene if getattr(args, 'live_view', False) else None, args.run/'live')
        gravity_context=research_physics(args.asap_root/'assets', args.run, profile)
        with gravity_context, obs, patch.object(SequencePlanner,'_update_tree',update), preview:
            tree=planner.plan(args.max_attempts,args.max_grippers,max_poses=args.max_poses,pose_reuse=0,
                early_term=True,timeout=None if deadline is None else max(.001, deadline-time.monotonic()),debug=0)
        session.close_target()
        stop=session.failure or planner.stop_msg
        if planner.stop_msg=='exception' and not session.failure: stop='native_exception'
    except GravityError:
        raise
    except Exception as exc:
        stop=session.failure or type(exc).__name__+': '+str(exc)
    finally:
        scratch.cleanup()
    elapsed=time.monotonic()-started
    session.inc.leave(set())
    return finalize(session,stop,elapsed)
