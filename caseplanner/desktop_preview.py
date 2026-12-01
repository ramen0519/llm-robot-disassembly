"""Exchange sampled, complete frames between the WSL solver and the Windows viewer."""
import json
import math
import os
import re
from collections import deque
from typing import NamedTuple

from .desktop_job import optional_json
from .io import location

HISTORY = 72
FRAME = re.compile(r'^(path|stability)-([0-9]{9,})[.]json$')


def frame_name(stage, seq):
    return '%s-%09d.json' % (stage, seq)


def atomic_json(path, row):
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf8') as stream:
        json.dump(row, stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    os.replace(str(temp), str(path))


class FrameStore:
    """Publish each sample once at a new filename. A Windows reader can hold an older frame."""
    def __init__(self, folder):
        self.folder = location(folder)
        self.folder.mkdir()
        self.latest = 0
        self.recent = deque()
        self.retired = deque()
        self.last_stage = {}

    def prune(self):
        # Only retire the disposable frames created by this writer in its fresh run directory.
        for _ in range(min(4, len(self.retired))):
            path = self.retired.popleft()
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            except PermissionError:
                self.retired.append(path)

    def publish(self, row):
        stage = row['stage']
        if stage not in ('path','stability'):
            raise ValueError('unknown preview stage')
        seq = self.latest+1
        path = self.folder/frame_name(stage,seq)
        atomic_json(path, dict(row, seq=seq))
        self.latest = seq
        self.last_stage[stage] = seq
        self.recent.append(path)
        if len(self.recent)>HISTORY:
            self.retired.append(self.recent.popleft())
        self.prune()

    def finish(self, dropped):
        self.prune()
        atomic_json(self.folder/'index.json', dict(version=2, latest=self.latest, slots=HISTORY,
                    first=max(1,self.latest-HISTORY+1), dropped=dropped, last_by_stage=self.last_stage))


class Window(NamedTuple):
    first: int
    latest: int
    slots: int
    last_by_stage: dict


def read_window(folder):
    # Names are published atomically. Polling does not hold open a shared mutable file.
    stages = {}
    earliest = None
    try:
        with os.scandir(location(folder)) as entries:
            for entry in entries:
                match = FRAME.fullmatch(entry.name)
                if match:
                    stage, digits = match.groups()
                    seq = int(digits)
                    earliest = seq if earliest is None else min(seq,earliest)
                    stages[stage] = max(seq, stages.get(stage,0))
    except (FileNotFoundError, PermissionError, NotADirectoryError):
        return None
    if stages:
        last=max(stages.values())
        first=max(earliest,last-HISTORY+1)
        return Window(first,last,HISTORY,{k:v for k,v in stages.items() if v>=first})
    # Read previews saved with the earlier ring layout.
    row = optional_json(folder/'index.json')
    if not isinstance(row, dict) or row.get('version') != 1:
        return None
    first, last, slots = (row.get(k) for k in ('first','latest','slots'))
    if not all(type(v) is int for v in (first,last,slots)):
        return None
    if not (1 <= first <= last and last-first < slots <= 256):
        return None
    markers = row.get('last_by_stage', {})
    stages = {k:v for k,v in markers.items() if k in ('path','stability') and type(v) is int and first<=v<=last} if isinstance(markers,dict) else {}
    return Window(first, last, slots, stages)


def read_frame(folder, seq, slots):
    row = None
    for stage in ('path','stability'):
        row = optional_json(folder/frame_name(stage,seq))
        if row is not None:
            break
    if row is None:
        row = optional_json(folder/('frame-%02d.json' % (seq % slots)))
    if (isinstance(row, dict) and row.get('seq') == seq and row.get('stage') in ('path', 'stability')
            and isinstance(row.get('views'), dict) and all(isinstance(row['views'].get(v), str) for v in ('top','oblique'))):
        return row
    return None


def describe(row, names, source):
    target = row['target']
    name = names.get(target, '부품 '+str(target))
    status = {'checking':'검사 중','pass':'통과','not_passed':'미통과','timeout':'시간 초과',
              'interrupted':'중단'}.get(row['status'], '판정 대기')
    value = row.get('displacement_mm')
    distance = ('%.2f mm' % value) if isinstance(value, (int,float)) and math.isfinite(value) else None
    if row['stage'] == 'path':
        axes = {(1,0,0):'+X',(-1,0,0):'−X',(0,1,0):'+Y',(0,-1,0):'−Y',(0,0,1):'+Z',(0,0,-1):'−Z'}
        vector = row.get('action') or []
        direction = axes.get(tuple(vector), ', '.join('%.2f' % x for x in vector))
        title = f'{source}  ·  경로 검사 {row["check"]}  ·  {name}  ·  {status}'
        text = '주황 = 빼 보는 부품'
        if direction:
            text += '   |   힘 방향 '+direction
        if distance is not None:
            text += '   |   실제 이동 '+distance
    else:
        title = f'{source}  ·  {name} 제거 후 안정성 검사 {row["check"]}  ·  {status}'
        text = '파랑 = 자유 부품   |   초록 = 고정·지지'
        if distance is not None:
            text += '   |   최대 이동 '+distance
        if row.get('reported'):
            text += '   |   검사기가 지목한 부품 '+', '.join(names.get(p,p) for p in row['reported'])
    return title+'\n'+text
