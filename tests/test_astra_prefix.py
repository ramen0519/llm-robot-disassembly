"""Snapshot & request matching for a recorded RedMax ranking continuation. No provider access."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import shutil
import tempfile
import unittest

from caseplanner.astra import ModelError
from caseplanner.astra_prefix import RankPrefix, comparable, records


SOURCE=Path(__file__).resolve().parents[1]/'runs/astra_training20_asap_gravity_20261124_01/02275'


def reidentify(request,index):
    changed=copy.deepcopy(request)
    content=changed['input'][0]['content'][0]
    packet=json.loads(content['text'])
    packet['request_id']='new_request_'+str(index)
    packet['state']['state_id']='new_state_'+str(index)
    content['text']=json.dumps(packet)
    return changed,packet


@unittest.skipUnless((SOURCE/'export_v1.json').is_file(),'requires the recorded 02275 ranking ledger')
class SavedRanking(unittest.TestCase):
    def setUp(self):
        target=tempfile.TemporaryDirectory()
        self.addCleanup(target.cleanup)
        self.dest=Path(target.name)
        (self.dest/'input').mkdir()
        for name in ('input/geometry.json','input/part_mapping.json','input/top.png','input/oblique.png','physics.json','frozen_index.json'):
            shutil.copyfile(SOURCE/name,self.dest/name)
        self.prefix=RankPrefix(SOURCE,self.dest)
        self.client=SimpleNamespace(previous=None)
        self.sent=[r['request'] for r in records(SOURCE/'api.jsonl') if r['kind']=='dispatch']

    def test_recorded_responses_can_be_replayed_without_a_new_dispatch(self):
        for i,req in enumerate(self.sent):
            changed,p=reidentify(req,i)
            self.assertEqual(comparable(req),comparable(changed))
            reply=self.prefix.take(self.client,changed,p['request_id'],p['state']['state_id'])
            self.assertEqual(reply['request_id'],p['request_id'])
            self.assertEqual(set(reply['ranking']),set(p['valid_candidates']))
        self.assertGreater(len(self.sent), 1)
        self.assertEqual(self.prefix.count,len(self.sent))
        self.assertFalse(self.prefix.entries)
        self.assertTrue(all(r['new_api_calls']==0 for r in records(self.dest/'api.jsonl')))

    def test_new_failure_cannot_reuse_a_historical_rank(self):
        changed,p=reidentify(self.sent[0],0)
        p['failure']={'result':'different'}
        changed['input'][0]['content'][0]['text']=json.dumps(p)
        with self.assertRaises(ModelError): self.prefix.take(self.client,changed,p['request_id'],p['state']['state_id'])
        self.assertEqual(len(self.prefix.entries),len(self.sent))
        self.assertFalse((self.dest/'api.jsonl').exists())

    def test_changed_image_or_physics_is_rejected(self):
        p=self.dest/'input/top.png'
        with p.open('ab') as image: image.write(b'changed')
        with self.assertRaises(ModelError): RankPrefix(SOURCE,self.dest)
        shutil.copyfile(SOURCE/'input/top.png',p)
        f=self.dest/'physics.json'
        data=json.loads(f.read_text())
        data['max_grippers']=200
        f.write_text(json.dumps(data))
        with self.assertRaises(ModelError): RankPrefix(SOURCE,self.dest)
