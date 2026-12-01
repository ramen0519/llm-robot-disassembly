"""Validation shared by the case registry and the offline delivery adapter."""


def validate_guidance(reply, facts):
    fields = {'decision', 'applies_when', 'strategy', 'evidence_refs', 'skip_reason'}
    if not isinstance(reply, dict) or set(reply) != fields:
        raise ValueError('guidance fields')
    refs = reply['evidence_refs']
    if not isinstance(refs, list) or not all(isinstance(r, str) and r in facts for r in refs):
        raise ValueError('invalid evidence reference')
    if reply['decision'] == 'skip':
        if (reply['applies_when'] is not None or reply['strategy'] is not None
                or not isinstance(reply['skip_reason'], str) or not reply['skip_reason'].strip()):
            raise ValueError('invalid skip')
        return False
    if (reply['decision'] != 'create' or reply['skip_reason'] is not None or not refs
            or not all(isinstance(reply[k], str) and reply[k].strip() and len(reply[k]) <= 700
                       for k in ('applies_when', 'strategy'))):
        raise ValueError('ungrounded guidance contract')
    return True


def verified(chain, start, target):
    if not chain or chain[-1]['part'] != target:
        return False
    node, remaining = start, None
    for step in chain:
        before, after = set(step['before']), set(step['after'])
        if (step['parent_uid'] != node or not step['accepted'] or not step['physics_pass']
                or step['part'] not in before or before - {step['part']} != after
                or (remaining is not None and before != remaining)):
            return False
        node, remaining = step['child_uid'], after
    return True
