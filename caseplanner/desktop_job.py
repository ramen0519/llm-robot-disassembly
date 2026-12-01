"""Inputs, immutable run directories and result summaries for the local Windows UI."""
import json
import os
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path, PureWindowsPath
import stat
import subprocess
import sys
import time
import uuid

from caseplanner.io import read, write

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / 'runs' / 'desktop'
DEMO = ROOT / 'examples' / 'desktop_demo' / 'three_parts.step'
MODES = {'gnn': 'ASAP GNN', 'astra': 'Astra', 'prepare': '입력 미리보기'}


def local_path(value, allow_missing=False):
    """Check the volume and each component before following any links."""
    path = PureWindowsPath(str(value).strip().strip('"'))
    if (not path.is_absolute() or path.drive.upper() not in ('C:', 'F:') or '..' in path.parts
            or any(':' in item for item in path.parts[1:])):
        raise ValueError('C 또는 F의 전체 경로를 지정해 주세요.')
    result = Path(path)
    for component in (*reversed(result.parents), result):
        try:
            attributes = component.lstat().st_file_attributes
        except FileNotFoundError:
            if allow_missing:
                return result
            raise
        if attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError('연결 폴더 또는 온라인 파일입니다. 로컬 C 또는 F에 복사한 뒤 선택해 주세요.')
    return result


def source_details(raw):
    path = local_path(raw)
    if path.is_dir():
        config = False
        count = 0
        for child in path.iterdir():
            if child.name.lower() == 'config.json' or child.suffix.lower() == '.obj':
                local_path(child)
                if child.is_file():
                    if child.name == 'config.json':
                        config = True
                    elif child.suffix.lower() == '.obj':
                        count += 1
                    else:
                        raise ValueError('config.json 및 .obj 확장자는 소문자로 지정해 주세요.')
        if count < 2:
            raise ValueError('한 폴더에 부품별 .obj 파일이 두 개 이상 있어야 합니다.')
        return path, 'obj', config
    if path.suffix.lower()=='.obj':
        return path, 'obj_file', False
    if path.suffix.lower() in ('.stp', '.step'):
        return path, 'step', False
    if path.suffix.lower() == '.json' and path.name.lower() != 'config.json':
        data = read(path)
        if not isinstance(data, dict) or not isinstance(data.get('parts'), list) or data.get('unit') not in ('mm','cm','m','inch'):
            raise ValueError('단위와 parts 목록이 있는 부품 배치 JSON을 선택해 주세요.')
        for row in data['parts']:
            name = row.get('mesh') if isinstance(row, dict) else None
            if not isinstance(name, str) or PureWindowsPath(name).name != name or not name.lower().endswith('.obj'):
                raise ValueError('배치 JSON의 mesh는 같은 폴더에 있는 OBJ여야 합니다.')
            local_path(path.parent/name)
        return path, 'manifest', False
    raise ValueError('STEP, object별로 구분된 OBJ 또는 부품별 OBJ 폴더를 선택해 주세요.')


def job_arguments(form):
    path, kind, config = source_details(form['source'])
    mode = form['mode']
    if mode not in MODES:
        raise ValueError('실행 방식을 선택해 주세요.')
    label = form.get('assembly_label') or (path.name if kind == 'obj' else path.stem)
    args = ['--mode', mode, '--input', str(path), '--assembly', label, '--family', label]
    if kind in ('obj','obj_file'):
        if form.get('unit') in ('mm','cm','m','inch'):
            args += ['--unit', form['unit']]
        if kind=='obj' and not config and form.get('placed'):
            args.append('--assembled-obj')
    if form.get('base') not in (None, ''):
        args += ['--base', str(form['base'])]
    if mode == 'prepare':
        return args
    if form.get('live_view', True):
        args.append('--live-view')
    return args + run_limits(form)


def run_limits(form):
    """Validate UI limits without opening CAD while the consent dialog is pending."""
    try:
        seconds, attempts = int(form['minutes'])*60, int(form['attempts'])
    except (ValueError, TypeError, OverflowError):
        raise ValueError('탐색 시간과 후보 수는 양의 정수로 입력해 주세요.') from None
    if min(seconds, attempts) < 1:
        raise ValueError('탐색 시간과 후보 수는 양의 정수로 입력해 주세요.')
    args = ['--seconds', str(seconds), '--max-attempts', str(attempts)]
    if form['mode'] == 'astra':
        try:
            calls, usd = int(form['calls']), Decimal(str(form['usd']))
        except (InvalidOperation, ValueError, TypeError, OverflowError):
            raise ValueError('Astra 호출 수와 달러 예산을 숫자로 입력해 주세요.') from None
        if calls < 1 or not usd.is_finite() or usd <= 0:
            raise ValueError('Astra의 호출 수와 달러 예산은 0보다 커야 합니다.')
        if not form.get('paid_consent'):
            raise ValueError('Astra 실행에는 입력 전송과 예산 확인이 필요합니다.')
        args += ['--max-calls', str(calls), '--max-usd', str(usd),
                 '--max-path', str(attempts*6), '--max-stability', str(attempts*4)]
    return args


def new_job(form, parent=JOBS):
    job_arguments(form)
    # Validate the existing ancestor before creating any results below it.
    parent = local_path(parent, allow_missing=True)
    parent.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:8]
    job = local_path(parent)/name
    job.mkdir()
    write(job/'request.json', form)
    return job


def python_console():
    console = Path(sys.executable).with_name('python.exe')
    return str(console if console.is_file() else Path(sys.executable))


def execute_job(job, started_at=None):
    """Finish writing status even when the interactive window is closed."""
    if started_at is None:
        started_at = time.monotonic()
    exit_record = {}
    try:
        form = read(job/'request.json')
        args = job_arguments(form) + ['--run', str(job/'run')]
        env = dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
        if form['mode'] != 'astra':
            env.pop('OPENAI_API_KEY', None)
        with (job/'worker.log').open('xb') as log:
            code = subprocess.run([python_console(), '-B', '-u', str(ROOT/'tools/run_sequence_native_experiment.py'),
                                   *args], cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                  stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW).returncode
    except (OSError, ValueError, KeyError) as exc:
        code = 2
        exit_record['reason'] = str(exc)
    exit_record.update(code=code, elapsed_seconds=max(0, int(time.monotonic() - started_at)))
    write(job/'exit.json', exit_record)
    return code


def start_job(form, started_at=None):
    if started_at is None:
        started_at = time.monotonic()
    job = new_job(form)
    try:
        proc = subprocess.Popen([python_console(), '-B', str(ROOT/'tools/disassembly_desktop.py'),
                                 '--worker', str(job), str(started_at)], cwd=ROOT, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW)
    except OSError as exc:
        write(job/'exit.json', {'code': 2, 'reason': str(exc),
                                'elapsed_seconds': max(0, int(time.monotonic() - started_at))})
        raise
    return job, proc


def optional_json(path):
    try:
        return read(path)
    except (FileNotFoundError, PermissionError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def part_names(run):
    geom = optional_json(run/'input/geometry.json') or {}
    return {row['part_id']: row.get('cad_name') or row['source_part_id'] for row in geom.get('parts', [])}


STOP_NAMES = {'solution found': '전체 순서를 찾았습니다.', 'timeout': '탐색 시간이 끝났습니다.',
              'budget reached': '후보 검사 한도에 도달했습니다.', 'budget exceeded': '후보 검사 한도에 도달했습니다.',
              'fully explored': '허용된 후보를 모두 확인했습니다.'}


def initial_stability_text(record, names):
    if not record:
        return '초기 안정성 측정 기록 없음'
    def named(pid):
        label = names.get(pid)
        return f'{label} ({pid})' if label and label != pid else str(pid)
    status = {'PASS':'통과', 'REJECTED':'불안정', 'UNKNOWN':'판정 보류', 'ERROR':'검사 오류'}[record['status']]
    base = record.get('fixed_base')
    fixed = '고정 부품 없음' if base is None else '고정 부품 ' + named(base)
    parts = ['RedMax 초기 안정성 · ' + status, fixed + ' · 추가 지지 0개']
    seconds = record.get('simulated_seconds')
    if seconds is not None:
        parts[-1] += f' · 관측 {seconds:g}초'
    gravity = record.get('gravity_measured_cm_s2')
    if gravity:
        parts[-1] += f' · 중력 {gravity[2]:g} cm/s² (Z)'
    reasons = {
        'initial_part_disconnected': '시작 시 다른 부품과의 접촉이 없는 부품을 검출했습니다.',
        'displacement_or_contact_lost': '움직임이 허용 범위를 넘었거나 처음 접촉한 부품과 떨어졌습니다.',
        'wall_time_limit': '초기 검사 시간을 모두 사용했습니다.',
        'inconclusive_native_result': '검증기에서 확정 판정을 받지 못했습니다.'}
    if record.get('reason') in reasons:
        parts.append(reasons[record['reason']])
    if record.get('flagged_part_ids'):
        parts.append('해당 부품   ' + ', '.join(map(named, record['flagged_part_ids'])))
    if record['status'] == 'REJECTED':
        parts.append('분해 시도에서는 허용된 지지와 자세로 다시 검사합니다.')
    return '\n'.join(parts)


def result_text(result, names):
    def named(pid):
        label = names.get(pid, pid)
        return pid if label == pid else f'{label} ({pid})'
    initial = initial_stability_text(result.get('initial_stability'), names)
    if result['status'] == 'PREPARED':
        return f"{result['parts']}개 부품을 확인했습니다", initial + '\n\n왼쪽에서 고정 부품과 탐색 방식을 선택할 수 있습니다.'
    if result['status'] in ('NOT_RUN','ERROR'):
        detail = str(result.get('detail') or result.get('outcome',''))
        if result.get('outcome') == 'initial_stability_unknown':
            return '초기 안정성 판정 보류', initial + '\n부품 순서 탐색은 시작하지 않았습니다.'
        return '실행 진단', (initial + '\n' + detail) if result.get('initial_stability') else detail
    chain = [named(step['part']) for step in result['chain']]
    title = {'COMPLETE': '전체 분해 완료', 'PARTIAL': '일부 분해', 'NO_REMOVAL': '검증된 제거 없음'}[result['status']]
    text = f"{result['accepted_removals']} / {result['required_removals']}개 제거"
    support = result.get('max_additional_support')
    if support is not None:
        text += f"   ·   추가 지지 최대 {support}개 / 누적 {result['cumulative_additional_support']}개"
    lines = [text, '', ' → '.join(chain) or '이번 조건에서 제거가 확인된 부품이 없습니다.']
    if result.get('remaining'):
        lines += ['', '남은 부품   ' + ', '.join(map(named, result['remaining']))]
    reason = result.get('stop', '')
    if reason:
        lines.append(STOP_NAMES.get(reason, '종료 사유   '+reason))
    if result.get('rank_source') == 'openai_responses':
        lines.append(f"API {result['api_calls']}회 · 사용량 기준 추정 {result['api_estimated_reported_usd']}달러")
    return title, '\n'.join(lines + ['', initial])
