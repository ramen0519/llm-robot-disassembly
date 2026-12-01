"""The checks below use synthetic physics/answers. No key or network is used."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import networkx as nx

from caseplanner.run import Session


class FailureRanking(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parts = ['0', 'A', 'B', 'C', 'D']
        args = SimpleNamespace(run=Path(temp.name), vision=Path(temp.name), rank_policy='on-failure',
                               base='0', max_attempts=64, max_grippers=4, max_poses=2, seconds=60,
                               proximity_mm=0.1, no_guidance_generation=True, evaluation=True)
        geometry = dict(parts=[{'part_id': p} for p in self.parts], nearby_relations=[])
        scene = SimpleNamespace(meshes=dict.fromkeys(self.parts), geom=geometry)
        observer = SimpleNamespace(check=lambda: None, deadline=float('inf'), checks=[])
        self.model = Mock(provider='offline_test')
        self.answers = []
        self.model.rank.side_effect = self.answer
        self.session = Session(args, scene, observer, self.model, SimpleNamespace(index='offline'), 'physics-fixture')
        self.tree = nx.DiGraph()
        self.select(self.parts)

    def answer(self, state, valid, feedback, hits):
        self.model.last_response = 'r' + str(self.model.rank.call_count)
        return (self.answers.pop(0) if self.answers else list(valid)), [h['case_id'] for h in hits]

    def select(self, parts):
        path = [list(ids) for ids, uid in self.session.active]
        end = path.index(parts)
        self.session.select(SimpleNamespace(G_path=path[:end+1]), self.tree, parts)

    def apply(self, parts, part, passed, stage='path', supports=()):
        s = self.session
        rest = [p for p in parts if p != part]
        action = [0, 0, 1] if passed or stage == 'stability' else None

        def synthetic(*args, **kwargs):
            for kind in (['path', 'stability'] if action else ['path']):
                checks = s.obs.checks
                key = 'check_%05d' % (len(checks) + 1)
                ok = passed or kind != stage
                checks.append(dict(id=key, stage=kind, passed=ok, outcome='pass' if ok else 'test_failure',
                                   trajectory=[], direction=action, evidence=None))
                s.obs.active['checks'].append(key)
            return dict(feasible=passed, parts_fix=list(supports) if passed else None,
                        action=action, part_move=part)

        info = s.simulate(synthetic, None, part, rest, [], None)
        self.tree.add_edge(tuple(parts), tuple(rest))
        s.accept(parts, rest, info)
        if passed and len(rest) > 2:
            self.select(rest)
        return rest

    def test_success_chain_only_calls_once_and_terminal_remains_native(self):
        s = self.session
        parts = self.parts
        for part in ['A', 'B', 'C']:
            self.assertEqual(s.rank(parts)[0], part)
            parts = self.apply(parts, part, True)
        self.apply(parts, 'D', True)
        self.assertEqual(self.model.rank.call_count, 1)
        self.assertEqual([x['chosen_by'] for x in s.best],
                         ['offline_test', 'retained_order', 'retained_order', 'ASAP terminal mass/base'])
        self.assertEqual([r['plan_response'] for r in s.selections], ['r1'] * 3)
        self.assertIsNone(s.selections[-1]['model_response'])

    def test_failure_replans_once_keeps_target_eligible_after_another_removal(self):
        s = self.session
        s.rank(self.parts)
        self.apply(self.parts, 'A', False, 'stability')
        self.assertEqual(self.model.rank.call_count, 1)
        s.close_target()
        failure, _ = s.last_feedback[s.root]
        s.last_feedback[s.root] = (failure, [dict(case_id='case7')])
        self.answers.append(['D', 'C', 'B'])
        self.assertEqual(s.rank(self.parts), ['D', 'C', 'B'])
        state, valid, fb, hits = self.model.rank.call_args[0]
        self.assertEqual((fb['target_part'], fb['result']), ('A', 'stability/test_failure'))
        self.assertEqual(valid, ['B', 'C', 'D'])
        self.assertEqual(s.selections[-1]['applied'], ['case7'])
        self.assertEqual(s.selections[-1]['reason'], 'target_exhausted')
        self.assertEqual(s.rank(self.parts), ['D', 'C', 'B'])
        parts = self.apply(self.parts, 'D', True)
        self.assertEqual(s.rank(parts), ['A', 'C', 'B'])
        self.assertEqual(s.selections[-1]['applied'], [])
        self.apply(parts, 'A', True)
        self.assertEqual(self.model.rank.call_count, 2)
        self.model.guidance.assert_not_called()
        self.assertEqual(s.registrations[0]['guidance_status'], 'disabled_for_run')

    def test_replan_counts_all_poses_without_confusing_path_stability_and_timeout(self):
        s = self.session
        s.rank(self.parts)
        self.apply(self.parts, 'A', False, 'stability')
        self.apply(self.parts, 'A', False)
        prior_path, instability, final_path = s.obs.checks
        instability.update(outcome='initial_disconnected', evidence={'returned_part_ids': ['C']})
        final_path.update(outcome='timeout', direction=[0, -1, 0])
        s.close_target()
        s.rank(self.parts)
        feedback = self.model.rank.call_args[0][2]
        self.assertEqual(feedback['result'], 'path/timeout')
        self.assertIsNone(feedback['evidence'])
        self.assertEqual(feedback['observed_search'], dict(
            pose_trials=2, pose_trials_with_path=1, tested_force_directions_xyz=[prior_path['direction'], [0, -1, 0]],
            path_outcomes={'pass': 1, 'timeout': 1}, stability_outcomes={'initial_disconnected': 1},
            stability_reported_parts_by_outcome={'initial_disconnected': {'count': 1, 'ids': ['C']}},
            last_check_id=final_path['id']))
        self.assertEqual(self.model.rank.call_count, 2)

    def test_current_path_neighbours_survive_an_unavailable_image_and_are_not_evidence_of_collision(self):
        s = self.session
        s.rank(self.parts)
        self.apply(self.parts, 'A', False)
        rec = s.obs.checks[-1]
        rec.update(outcome='path_search_failed', direction=[0, 0, -1], endpoint=dict.fromkeys(self.parts))
        s.neighbours = Mock(return_value=['D', 'B'])
        s.scene.render = Mock(side_effect=RuntimeError('no rendered PNG'))
        s.close_target()
        s.rank(self.parts)
        feedback = self.model.rank.call_args[0][2]
        self.assertIsNone(feedback['evidence'])
        self.assertEqual(feedback['observed_search']['endpoint_neighbours'],
                         {'count': 2, 'ids': ['B', 'D'], 'threshold_mm': 0.1})
        self.assertFalse(feedback['observed_search']['stability_outcomes'])
        self.assertFalse(self.model.rank.call_args[0][3])

    def test_large_endpoint_neighbour_set_reports_count_without_arbitrarily_favouring_ids(self):
        s = self.session
        s.rank(self.parts)
        self.apply(self.parts, 'A', False)
        s.obs.checks[-1].update(outcome='path_search_failed', endpoint={'A': None})
        s.neighbours = Mock(return_value=[str(n) for n in range(12)])
        s.scene.render = Mock(side_effect=RuntimeError('no PNG'))
        s.close_target()
        s.rank(self.parts)
        feedback = self.model.rank.call_args[0][2]
        self.assertEqual(feedback['observed_search']['endpoint_neighbours'], {'count': 12, 'threshold_mm': 0.1})

    def test_stability_uses_the_returned_parts_and_counts_only_actual_extra_supports(self):
        s = self.session
        s.rank_policy = 'every-state'
        s.rank(self.parts)
        self.apply(self.parts, 'A', False, 'stability')
        rec = s.obs.checks[-1]
        rec.update(outcome='stability_failed', evidence={'returned_part_ids': ['C']}, fixed=['0', 'D'])
        s.close_target()
        s.rank(self.parts)
        feedback = self.model.rank.call_args[0][2]
        self.assertEqual(feedback['evidence'], {'returned_part_ids': ['C']})
        self.assertEqual(feedback['observed_search']['last_additional_support_count'], 1)
        self.assertEqual(feedback['observed_search']['stability_outcomes'], {'stability_failed': 1})
        self.assertNotIn('endpoint_neighbours', feedback['observed_search'])
        s.rank(self.parts)
        self.assertIsNone(self.model.rank.call_args[0][2])

    def test_failed_child_plan_does_not_replace_ancestor_on_backtracking(self):
        s = self.session
        s.rank(self.parts)
        child = self.apply(self.parts, 'A', True)
        s.rank(child)
        self.apply(child, 'B', False)
        s.close_target()
        self.answers.append(['D', 'C'])
        self.assertEqual(s.rank(child), ['D', 'C'])
        self.select(self.parts)
        self.assertEqual(s.rank(self.parts), ['B', 'C', 'D'])
        self.assertEqual(s.selections[-1]['plan_response'], 'r1')
        self.assertEqual(self.model.rank.call_count, 2)

    def test_an_unsuccessful_pose_then_success_does_not_trigger_a_replan(self):
        s = self.session
        s.rank(self.parts)
        self.apply(self.parts, 'A', False)
        child = self.apply(self.parts, 'A', True)
        s.close_target()
        s.rank(child)
        self.assertEqual(self.model.rank.call_count, 1)
        self.assertEqual(s.inc.events, {})

    def test_interrupted_physics_does_not_create_failure_guidance(self):
        s = self.session
        s.rank(self.parts)
        self.apply(self.parts, 'A', False)
        s.failure = 'wall_time'
        s.close_target()
        self.assertFalse(s.last_feedback)
        self.assertFalse(s.inc.events)
        self.assertEqual(self.model.rank.call_count, 1)

    def test_malformed_replan_stops_without_committing_it(self):
        s = self.session
        s.rank(self.parts)
        self.apply(self.parts, 'A', False)
        s.close_target()
        self.answers.append(['B', 'B', 'X'])
        with self.assertRaisesRegex(ValueError, 'cover the current candidates'):
            s.rank(self.parts)
        self.assertEqual(s.plans[s.root].response_id, 'r1')
        self.assertEqual(len(s.selections), 1)
        self.assertFalse(s.best)

    def test_replan_costs_belong_to_current_branch_and_distinguish_zero_from_root(self):
        s = self.session
        s.rank(self.parts)
        root_state = self.model.rank.call_args[0][0]
        self.assertEqual(root_state['fixed_base'], '0')
        self.assertIsNone(root_state['last_transition'])
        self.assertIsNone(root_state['max_additional_support'])
        self.assertIsNone(root_state['cumulative_additional_support'])
        child = self.apply(self.parts, 'A', True, supports=['B', 'D'])
        s.rank(child)
        self.apply(child, 'B', False)
        s.close_target()
        s.rank(child)
        state = self.model.rank.call_args[0][0]
        self.assertEqual(state['last_transition'], dict(part_id='A', result='PASS', additional_support_count=2))
        self.assertEqual((state['max_additional_support'], state['cumulative_additional_support']), (2, 2))
        grandchild = self.apply(child, 'C', True, supports=['D'])
        s.rank(grandchild)
        state = s.selections[-1]['state']
        self.assertEqual((state['max_additional_support'], state['cumulative_additional_support']), (2, 3))
        self.select(self.parts)
        s.rank(self.parts)
        branch = self.apply(self.parts, 'D', True)
        s.rank(branch)
        state = s.selections[-1]['state']
        self.assertEqual(state['last_transition']['additional_support_count'], 0)
        self.assertEqual((state['max_additional_support'], state['cumulative_additional_support']), (0, 0))

    def test_guidance_receives_measured_step_costs_and_only_present_cad_neighbours(self):
        s = self.session
        s.args.no_guidance_generation = False
        from test_relation_lessons import fixture
        s.relation_geometry=fixture(('B','C','D'))
        s.library.search_relations=lambda query: []
        s.scene.geom['nearby_relations'] = [dict(parts=['A','B']), dict(parts=['B','D'])]
        self.model.guidance.return_value = dict(decision='skip', applies_when=None, strategy=None,
                                                evidence_refs=[], skip_reason='Single recovery.')
        s.rank(self.parts)
        child = self.apply(self.parts, 'A', True, supports=['D'])
        s.rank(child)
        self.apply(child, 'B', False, 'stability')
        s.obs.checks[-1].update(outcome='stability_failed',evidence={'returned_part_ids':['D']})
        s.close_target()
        s.rank(child)
        grandchild = self.apply(child, 'C', True, supports=['B','D'])
        s.rank(grandchild)
        self.apply(grandchild, 'B', True)
        self.model.guidance.assert_called_once()
        event, facts = self.model.guidance.call_args[0]
        self.assertEqual(facts['failure']['near'], [dict(parts=['B','D'])])
        self.assertIn('initial CAD', facts['failure']['near_frame'])
        self.assertEqual(facts['failure']['initial_cad_relation']['role'],'reported_by_stability_check')
        self.assertIn('initial_pair',facts[event['chain'][0]['attempt']])
        self.assertEqual([facts[st['attempt']]['additional_support_count'] for st in event['chain']], [2, 0])
        self.assertFalse(s.registrations[0]['case_id'])

    def test_latest_failure_looks_up_its_own_roles_even_without_images(self):
        from test_relation_lessons import fixture
        s=self.session
        s.relation_geometry=fixture()
        s.library.search_relations=Mock(return_value=[])
        s.neighbours=Mock(return_value=['B'])
        s.scene.render=Mock(side_effect=RuntimeError('no image'))
        s.rank(self.parts)
        self.apply(self.parts,'A',False)
        s.obs.checks[-1].update(outcome='path_search_failed',endpoint={'A':None})
        s.close_target()
        self.apply(self.parts,'A',False,'stability')
        s.obs.checks[-1].update(outcome='stability_failed',evidence={'returned_part_ids':['C']})
        s.close_target()
        calls=s.library.search_relations.call_args_list
        self.assertEqual([c[0][0]['role'] for c in calls],['near_at_path_endpoint','reported_by_stability_check'])
        self.assertEqual([c[0][0]['neighbours'][0]['part']['part_id'] for c in calls],['B','C'])
        self.assertEqual(next(iter(s.inc.events.values()))['representative']['stage'],'path')
        self.assertEqual(s.last_feedback[s.root][0]['initial_cad_relation']['role'],'reported_by_stability_check')

    def test_legacy_control_recontacts_model_after_pass(self):
        s = self.session
        s.rank_policy = 'every-state'
        s.rank(self.parts)
        child = self.apply(self.parts, 'A', True)
        self.answers.append(['D', 'C', 'B'])
        self.assertEqual(s.rank(child), ['D', 'C', 'B'])
        self.assertEqual(self.model.rank.call_count, 2)
        self.assertEqual(s.selections[-1]['reason'], 'every_state')
