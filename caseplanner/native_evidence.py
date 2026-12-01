"""Observe native GNN trials without choosing candidates or changing their outcomes."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
from .io import append, digest, read, write


class GnnEvidence:
    def __init__(self,args,scene):
        self.args,self.scene,self.run=args,scene,args.run
        self.attempts=[]
        self.edges={}
        self.stop=None
        self.id=args.run.name

    @contextmanager
    def observe(self):
        import time
        from plan_sequence import physics_planner as ph
        from plan_sequence.planner.base import SequencePlanner
        from .observe import Observer, Limit
        from .run import jsonable
        self.obs=Observer(self.run,self.args,ph)
        original=SequencePlanner._simulate
        update=SequencePlanner._update_tree

        def simulate(planner,part_move,parts_rest,parts_removed,pose,**options):
            if len(self.attempts)>=self.args.max_attempts:
                self.stop='composite_limit'
                raise Limit(self.stop)
            a=dict(id='attempt_%04d'%(len(self.attempts)+1),part=part_move,before=sorted(parts_rest+[part_move]),
                   after=list(parts_rest),pose=jsonable(pose),checks=[],accepted=False)
            self.attempts.append(a)
            self.obs.active=a
            append(self.run/'events.jsonl',dict(kind='attempt_start',attempt=a['id'],part=part_move))
            try:
                info=original(planner,part_move,parts_rest,parts_removed,pose,**options)
                a['raw']=jsonable(info)
                return info
            except Limit as exc:
                self.stop=str(exc)
                raise
            finally:
                append(self.run/'events.jsonl',dict(kind='attempt_return',attempt=a))

        def observed_update(planner,tree,parent,child,n_eval,sim_info):
            result=update(planner,tree,parent,child,n_eval,sim_info)
            attempt=self.obs.active
            if sim_info['feasible'] and tree.edges[tuple(parent),tuple(child)]['sim_info'] is sim_info:
                attempt['accepted']=True
                self.edges[(tuple(parent),tuple(child))]=attempt
            return result

        with self.obs, patch.object(SequencePlanner,'_simulate',simulate), patch.object(SequencePlanner,'_update_tree',observed_update):
            yield

    def capture_tree(self,tree):
        # A later visit may replace an edge. Export only the surviving verified edge.
        self.edges={edge:a for edge,a in self.edges.items() if tree.has_edge(*edge)
                    and tree.edges[edge]['sim_info']['feasible']}

    def finish(self,result):
        from .deliver import video,write_export
        checks={r['id']:r for r in self.obs.checks}
        chain=[]
        uid=digest([self.id,sorted(self.scene.meshes)])
        for edge in result['chain']:
            a=self.edges[(tuple(edge['before']),tuple(edge['after']))]
            raw=a['raw']
            path=next(checks[k] for k in a['checks'] if checks[k]['stage']=='path' and checks[k].get('passed')
                      and checks[k].get('direction')==raw['action'])
            supports=[k for k in a['checks'] if checks[k]['stage']=='stability' and checks[k].get('passed')]
            next_uid=digest([uid,a['id'],edge['after']])
            chain.append(dict(edge,parent_uid=uid,child_uid=next_uid,accepted=True,physics_pass=True,attempt=a['id'],
                chosen_by='ASAP terminal mass/base' if len(edge['before'])==2 else 'official_asap_gnn',
                pose=raw['pose'],direction=raw['action'],fixed_base=raw['base_part'],path_check=path['id'],
                path=path['trajectory'],stability_checks=supports,check_evidence=['checks/'+k+'.json' for k in a['checks']]))
            uid=next_uid
        self.best=chain
        if self.stop: result['stop']=self.stop
        raw_result=result['native_stats']
        write(self.run/'physics.json',dict(settings=read(self.run/'gnn/settings.json'),actual_checks=self.obs.count,
               native_stats=raw_result,checker='official ASAP/RedMax'))
        write(self.run/'attempts.json',self.attempts)
        try:
            media=video(self,checks)
        except Exception as exc:
            media=dict(status='MEDIA_ERROR',detail=str(exc),video=None)
        write(self.run/'media.json',media)
        result.update(chain=chain,counts=self.obs.count,composite_attempts=len(self.attempts),run_id=self.id,
            new_cases=[],guidance_count=0,learning='GNN baseline; physical observations retained',media_status=media['status'])
        write(self.run/'result.json',result)
        write_export(self.run,self.scene.geom,result)
