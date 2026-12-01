"""Start the local, Korean-language CAD disassembly desktop application."""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from caseplanner.desktop_job import (DEMO, JOBS, MODES, execute_job, local_path, optional_json,
                                     part_names, initial_stability_text, result_text, run_limits, source_details, start_job)


def worker(path, started_at=None):
    job = local_path(path)
    if job.parent != JOBS or (job/'exit.json').exists():
        raise ValueError('invalid or finished desktop job')
    return execute_job(job, float(started_at) if started_at is not None else None)


if __name__ == '__main__' and sys.argv[1:2] == ['--worker']:
    raise SystemExit(worker(*sys.argv[2:]))

import tkinter as tk
from tkinter import messagebox, ttk
from cad_picker import choose_cad
from caseplanner.desktop_preview import describe, read_frame, read_window

BG, PAPER, INK, MUTED = '#EEF2F2', '#FFFFFF', '#173034', '#51686C'
NAVY, TEAL, LINE = '#163A40', '#006D66', '#CFDBDB'
FONT = '맑은 고딕'
NO_BASE = '지정 안 함'


def duration_text(seconds):
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f'{hours}시간 {minutes:02d}분 {seconds:02d}초'
    if minutes:
        return f'{minutes}분 {seconds:02d}초'
    return f'{seconds}초'


class PlannerWindow:
    def __init__(self, root):
        self.root = root
        root.title('CAD 분해 플래너')
        root.configure(bg=BG)
        root.geometry('1060x730')
        root.minsize(800, 585)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('.', font=(FONT,10))
        style.configure('TButton', padding=(10,6), foreground=INK, background=PAPER, bordercolor=LINE)
        style.map('TButton', background=[('active','#E7F1EF')])
        style.configure('Go.TButton', background=TEAL, foreground='white', padding=(16,9), borderwidth=0,
                        font=(FONT,11,'bold'))
        style.map('Go.TButton', background=[('disabled','#78918F'),('active','#005851')],
                  foreground=[('disabled','#F4F8F7')])
        style.configure('TCombobox', padding=4, fieldbackground=PAPER)
        style.configure('TEntry', padding=4)
        self.source = None
        self.job = self.proc = self.picture = self.timer = None
        self.image_key = None
        self.busy = False
        self.expanded = False
        self.names = {}
        self.labels = {NO_BASE: ''}
        self.kind = self.loaded_as = None
        self.reused_input = None
        self.method, self.base = tk.StringVar(value='gnn'), tk.StringVar(value=NO_BASE)
        self.unit, self.placed = tk.StringVar(value='단위 선택'), tk.BooleanVar(value=False)
        self.minutes, self.attempts = tk.StringVar(value='3'), tk.StringVar(value='16')
        self.calls, self.usd = tk.StringVar(value='4'), tk.StringVar(value='1.00')
        self.view = tk.StringVar(value='oblique')
        self.live_enabled = tk.BooleanVar(value=True)
        self.live_frame = self.live_timer = self.replay_next = None
        self.output_title = tk.StringVar(value='시작 대기')
        self.elapsed = tk.StringVar(value='')
        self.stage = tk.StringVar(value='RedMax · ASAP 공식 중력')
        self.caption = tk.StringVar(value='초기 조립 상태')
        self.started_at = None
        self.launcher = ThreadPoolExecutor(max_workers=1, thread_name_prefix='desktop-start')
        self.starting = None
        self.form = None

        head = tk.Frame(root, bg=NAVY, padx=26, pady=14)
        head.pack(fill='x')
        tk.Label(head, text='CAD 분해 플래너', bg=NAVY, fg='white', font=(FONT,20,'bold')).pack(side='left')
        self.elapsed_label = tk.Label(head, textvariable=self.elapsed, bg=NAVY, fg='white', font=(FONT,16,'bold'))
        self.elapsed_label.pack(side='right')
        tk.Label(head, textvariable=self.output_title, bg=NAVY, fg='#C9E2DF',
                 font=(FONT,12,'bold')).pack(side='right', padx=(8,10))
        body = tk.PanedWindow(root, orient='horizontal', sashwidth=8, bg=BG, bd=0)
        body.pack(fill='both', expand=True, padx=16, pady=14)
        shell = tk.Frame(body, bg=PAPER)
        body.add(shell, width=370, minsize=285, stretch='never')
        left_canvas = tk.Canvas(shell, bg=PAPER, highlightthickness=0, width=350)
        left_scroll = ttk.Scrollbar(shell, orient='vertical', command=left_canvas.yview)
        left_canvas.configure(yscrollcommand=left_scroll.set)
        left_scroll.pack(side='right', fill='y')
        left_canvas.pack(fill='both', expand=True)
        self.left = tk.Frame(left_canvas, bg=PAPER, padx=16, pady=14)
        item = left_canvas.create_window((0,0), window=self.left, anchor='nw')
        self.left.bind('<Configure>', lambda _:left_canvas.configure(scrollregion=left_canvas.bbox('all')))
        left_canvas.bind('<Configure>', lambda ev:left_canvas.itemconfig(item, width=ev.width))
        self.heading(self.left, '조립체')
        self.filename = self.label(self.left, '조립된 STEP · OBJ 파일 또는 OBJ 폴더', 11, INK)
        self.filename.pack(anchor='w', pady=(2,8))
        line = self.row(self.left)
        self.pick = ttk.Button(line, text='CAD 선택…', command=self.pick_source)
        self.pick.pack(side='left')
        self.example = ttk.Button(line, text='3부품 예제', command=lambda:self.set_source(DEMO))
        self.example.pack(side='left', padx=5)
        self.obj = tk.Frame(self.left, bg=PAPER)
        objrow = self.row(self.obj)
        self.label(objrow,'OBJ 단위').pack(side='left')
        ttk.Combobox(objrow, textvariable=self.unit, state='readonly', values=('자동 (mm)','mm','cm','m','inch'),
                     width=8).pack(side='left', padx=6)
        self.placed_check = tk.Checkbutton(self.obj, text='조립 좌표 확인됨', variable=self.placed,
                                           bg=PAPER, activebackground=PAPER, font=(FONT,10), fg=INK)
        self.obj_config = self.label(self.obj, '배치 파일 config.json 사용')
        self.divider = tk.Frame(self.left, height=1, bg=LINE)
        self.divider.pack(fill='x', pady=15)
        self.heading(self.left,'분해 방식')
        methods = self.row(self.left)
        for key, title in [('gnn','ASAP GNN · 무료'),('astra','Astra · 유료')]:
            tk.Radiobutton(methods, text=title, variable=self.method, value=key, command=self.options,
                           bg=PAPER, activebackground=PAPER, fg=INK, font=(FONT,10)).pack(side='left', padx=(0,8))
        self.pay = tk.Frame(self.left, bg=PAPER)
        self.pair(self.pay, '최대 호출 수', self.calls, '예산 (USD)', self.usd)
        self.base_title = self.label(self.left, '고정 부품', 10, MUTED)
        self.base_title.pack(anchor='w', pady=(11,3))
        self.combo = ttk.Combobox(self.left, textvariable=self.base, values=(NO_BASE,))
        self.combo.pack(fill='x')
        self.label(self.left, '미리보기에서 부품 이름을 확인할 수 있어요.', 9).pack(anchor='w',pady=(3,7))
        self.limits = ttk.Button(self.left, command=self.toggle)
        self.limits.pack(fill='x', pady=(2,5))
        self.advanced = tk.Frame(self.left, bg=PAPER)
        self.pair(self.advanced, '탐색 (분)', self.minutes, '후보 상한', self.attempts)
        tk.Checkbutton(self.advanced, text='실시간 물리검사 표시', variable=self.live_enabled,
                       bg=PAPER, activebackground=PAPER, font=(FONT,10), fg=INK).pack(anchor='w')
        self.actions = self.row(self.left)
        self.go = ttk.Button(self.actions, text='분해 시작', style='Go.TButton', command=lambda:self.launch(self.method.get()))
        self.go.pack(side='left', fill='x', expand=True)
        self.preview = ttk.Button(self.actions, text='미리보기', command=lambda:self.launch('prepare'))
        self.preview.pack(side='left', padx=(6,0))
        self.recent = ttk.Button(self.left, text='최근 실행 보기', command=self.last_job)
        self.recent.pack(fill='x', pady=(9,0))

        right = tk.Frame(body, bg=PAPER, padx=18, pady=14)
        body.add(right, minsize=335, stretch='always')
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=3)
        right.rowconfigure(4, weight=1)
        top = tk.Frame(right, bg=PAPER)
        top.grid(row=0,column=0,sticky='ew',pady=(0,7))
        self.label(top, '분해 장면', 13, INK, True).pack(side='left')
        for val, label in [('top','상면'),('oblique','대각선')]:
            tk.Radiobutton(top,text=label,variable=self.view,value=val,command=self.draw,indicatoron=False,
                           bg=PAPER,selectcolor='#CDE6E1',fg=INK,bd=0,padx=8,pady=3,font=(FONT,9)).pack(side='right',padx=1)
        self.canvas = tk.Canvas(right, bg='#F8FAFA', highlightbackground=LINE,highlightthickness=1)
        self.canvas.grid(row=1, column=0,sticky='nsew')
        self.canvas.bind('<Configure>', lambda _:self.draw())
        self.caption_label = self.label(right, '', 10, INK, var=self.caption)
        self.caption_label.configure(anchor='w', justify='left')
        self.caption_label.grid(row=2,column=0,sticky='ew',pady=(4,7))
        info = tk.Frame(right,bg=PAPER)
        info.grid(row=3,column=0,sticky='ew')
        self.label(info,'분해 결과',14,INK,True).pack(side='left')
        self.label(info,'',9,TEAL,var=self.stage).pack(side='right')
        self.text = tk.Text(right,height=6,wrap='word',padx=8,pady=6,bg='#F5F8F7',fg=INK,
                            font=(FONT,10),bd=0,state='disabled')
        self.text.grid(row=4,column=0,sticky='nsew',pady=6)
        links = tk.Frame(right, bg=PAPER)
        links.grid(row=5,column=0,sticky='ew')
        self.folder = ttk.Button(links,text='결과 폴더',command=lambda:self.open_artifact('folder'))
        self.folder.pack(side='left')
        self.movie = ttk.Button(links,text='실행 영상',command=lambda:self.open_artifact('video'))
        self.movie.pack(side='left',padx=5)
        self.replay = ttk.Button(links,text='최근 장면 재생',command=self.replay_frames)
        self.replay.pack(side='left')
        self.options()
        self.set_text('CAD를 고르고 분해 시작을 누르세요. 처음이라면 3부품 예제로 시험해 볼 수 있어요.')
        self.buttons()
        root.protocol('WM_DELETE_WINDOW', self.close)

    @staticmethod
    def label(parent, text, size=10, color=MUTED, bold=False, var=None):
        return tk.Label(parent,text=text,textvariable=var,font=(FONT,size,'bold' if bold else 'normal'),
                        bg=PAPER,fg=color,justify='left',anchor='w')
    def heading(self, parent, text):
        self.label(parent,text,13,INK,True).pack(anchor='w',pady=(0,6))
    @staticmethod
    def row(parent):
        box = tk.Frame(parent,bg=PAPER)
        box.pack(fill='x',pady=3)
        return box
    def pair(self,parent,label1,var1,label2,var2):
        bar = self.row(parent)
        for name, var in ((label1,var1),(label2,var2)):
            self.label(bar,name,9).pack(side='left')
            ttk.Entry(bar,textvariable=var,width=5).pack(side='left',padx=(4,8))
    def options(self):
        self.pay.pack_forget()
        if self.method.get() == 'astra':
            self.pay.pack(fill='x',before=self.base_title)
        self.advanced.pack_forget()
        if self.expanded:
            self.advanced.pack(fill='x',before=self.actions)
        self.limits.configure(text=f"탐색 {self.minutes.get()}분   ·   후보 {self.attempts.get()}개     {'접기' if self.expanded else '변경'}")
    def toggle(self):
        self.expanded = not self.expanded
        self.options()
    def set_text(self,text):
        self.text.configure(state='normal')
        self.text.delete('1.0','end')
        self.text.insert('1.0',text)
        self.text.configure(state='disabled')
    def buttons(self):
        state = 'disabled' if self.busy else 'normal'
        for button in (self.pick,self.example,self.recent):
            button.configure(state=state)
        previewing = self.busy and self.form['mode'] == 'prepare'
        self.go.configure(text='분해 진행 중…' if self.busy and not previewing else '분해 시작')
        self.preview.configure(text='준비 중…' if previewing else '미리보기')
        for button in (self.go,self.preview):
            button.configure(state=state if self.source else 'disabled')
        self.replay.configure(state='normal' if self.live_frame and not self.busy else 'disabled')
        self.folder.configure(state='normal' if self.job else 'disabled')
        self.movie.configure(state='normal' if self.job and (self.job/'run/execution.mp4').is_file() and not self.busy else 'disabled')

    def pick_source(self):
        path = choose_cad(self.root, self.source)
        if path is not None:
            self.set_source(path)
    def set_source(self, raw):
        if self.busy:
            return
        try:
            source, kind, config = source_details(raw)
        except (ValueError,OSError) as exc:
            messagebox.showwarning('입력 확인',str(exc),parent=self.root)
            return
        self.source, self.kind = source, kind
        self.job = self.form = self.loaded_as = self.reused_input = None
        self.reset_live()
        self.image_key = None
        self.filename.configure(text=source.name,wraplength=275)
        self.names = {}
        self.labels = {NO_BASE:''}
        self.base.set('0' if source == DEMO else NO_BASE)
        self.combo.configure(values=(NO_BASE,))
        self.obj.pack_forget()
        self.placed.set(False)
        self.unit.set('자동 (mm)')
        if kind in ('obj','obj_file'):
            self.obj.pack(fill='x', before=self.divider)
            self.placed_check.pack_forget()
            self.obj_config.pack_forget()
            if config: self.obj_config.pack(anchor='w')
        self.stage.set('RedMax · ASAP 공식 중력')
        self.output_title.set('시작 대기')
        self.elapsed.set('')
        self.set_text('미리보기를 누르면 RedMax가 현재 자세의 안정성을 검사합니다. 분해 시작을 누르면 같은 검사 후 제거 경로를 탐색합니다.')
        self.draw()
        self.buttons()

    def launch(self, mode):
        if self.busy or not self.source:
            return
        self.options()
        form = dict(source=str(self.source),display_source=str(self.source),assembly_label=(self.source.name if self.kind=='obj' else self.source.stem),mode=mode,unit=self.unit.get(),placed=self.placed.get(),
                    base=self.labels.get(self.base.get(),self.base.get().strip()),minutes=self.minutes.get(),
                    attempts=self.attempts.get(),calls=self.calls.get(),usd=self.usd.get(),paid_consent=False,
                    live_view=self.live_enabled.get())
        if self.reused_input and self.reused_input[0] == (self.source,self.unit.get(),self.placed.get()):
            form['source'] = str(self.reused_input[1])
        if mode == 'astra':
            try:
                run_limits(dict(form,paid_consent=True))
            except (OSError,ValueError) as exc:
                messagebox.showwarning('실행 조건 확인',str(exc),parent=self.root)
                return
            config = optional_json(ROOT/'configs/astra_cases_v1.json') or {}
            text = (f"{self.source.name} · {config.get('model','Astra')}\n최대 {form['calls']}회 · 프로그램 추정 한도 {form['usd']}달러 · 탐색 {form['minutes']}분\n\n"
                    "부품명·수치 형상·조립 이미지와 필요한 관측·해결지침을 OpenAI에 전송합니다.\n"
                    f"{config.get('endpoint', '')}\n\n실행할까요?")
            if not messagebox.askyesno('Astra 실행 확인',text,parent=self.root):
                return
            form['paid_consent'] = True
        self.busy = True
        self.started_at = time.monotonic()
        self.elapsed.set('경과 0초')
        self.output_title.set('시작 준비 중')
        self.set_text('입력을 확인하고 실행기를 준비하고 있습니다.')
        self.show_job(None, form)
        # Directory checks and process creation can take seconds on large inputs.
        self.starting = self.launcher.submit(start_job, form, self.started_at)
        self.timer = self.root.after(50, self.poll)

    def show_job(self, job, form):
        self.reset_live()
        self.job, self.form = job, form
        self.phase_text = self.loaded_as = self.image_key = None
        self.stage.set(MODES[form['mode']])
        self.draw()
        self.buttons()

    def schedule_poll(self):
        elapsed = max(0.0, time.monotonic() - self.started_at)
        self.elapsed.set('경과 ' + duration_text(elapsed))
        delay = max(1, ceil((int(elapsed) + 1 - elapsed) * 1000))
        if self.starting is not None:
            delay = min(100, delay)
        self.timer = self.root.after(delay, self.poll)

    def finish_elapsed(self, seconds=None):
        if seconds is None and self.started_at is not None:
            seconds = time.monotonic() - self.started_at
        self.elapsed.set('총 ' + duration_text(seconds) if seconds is not None else '')
        self.started_at = None

    def load_parts(self):
        if self.loaded_as == self.job:
            return
        names = part_names(self.job/'run')
        if not names:
            return
        self.names, self.loaded_as = names, self.job
        self.labels = {NO_BASE:''}
        self.labels.update({f'{name}  [{pid}]':pid for pid,name in names.items()})
        self.combo.configure(values=tuple(self.labels))
        base_id = self.form.get('base')
        self.base.set(next((key for key,pid in self.labels.items() if pid==base_id), NO_BASE))

    def poll(self):
        self.timer = None
        if self.starting is not None:
            if not self.starting.done():
                self.schedule_poll()
                return
            pending, self.starting = self.starting, None
            try:
                self.job, self.proc = pending.result()
            except Exception as exc:
                self.busy = False
                self.finish_elapsed()
                self.output_title.set('시작 실패')
                self.set_text(str(exc))
                self.buttons()
                return
            self.set_text('부품 배치와 두 시점의 이미지를 만들고 있습니다.')
            if self.form['mode'] != 'prepare' and self.form.get('live_view', True):
                self.live_tick()
        run = self.job/'run'
        self.load_parts()
        self.draw()
        finished = optional_json(self.job/'exit.json')
        if finished is None and self.proc is not None and self.proc.poll() is not None:
            # The worker may have published its record between our read and poll.
            finished = optional_json(self.job/'exit.json') or {
                'code': self.proc.returncode,
                'reason': '실행기가 종료 기록을 남기지 않고 멈췄습니다. 결과 폴더의 기록을 확인해 주세요.'}
        if finished is None:
            stage = 'CAD 읽는 중'
            report = optional_json(run/'input/initial_stability.json')
            if report:
                if report['status'] == 'ERROR':
                    stage = '초기 안정성 검사 오류'
                elif report['status'] == 'UNKNOWN':
                    stage = '초기 안정성 판정 보류'
                else:
                    stage = '입력 검사 완료' if self.form['mode']=='prepare' else '순서 탐색 및 물리검사 중'
            elif (run/'input/initial_stability_started.json').is_file():
                stage = 'RedMax 초기 안정성 검사 중'
            elif (run/'input/oblique.png').is_file():
                stage = '초기 안정성 검사 준비 중'
            self.output_title.set(stage)
            if self.phase_text != stage:
                self.phase_text = stage
                if report:
                    self.set_text(initial_stability_text(report, self.names))
                elif stage == 'RedMax 초기 안정성 검사 중':
                    self.set_text('부품을 빼기 전에 현재 조립 자세에 중력을 적용해 접촉과 움직임을 확인합니다.')
            self.schedule_poll()
            return
        self.show_finished(finished)

    def show_finished(self, finished):
        run = self.job/'run'
        self.load_parts()
        self.busy = False
        self.finish_elapsed(finished.get('elapsed_seconds'))
        self.proc = None
        self.update_frame()
        self.draw()
        result = optional_json(run/'result.json')
        if result:
            title, desc = result_text(result,self.names)
            if finished['code'] not in (0,3):
                title = '오류로 종료 · 저장된 결과'
            self.output_title.set(title)
            self.set_text(desc)
            if result['status']=='PREPARED' and self.source:
                # Use the exact source copy shown in the preview, including the placement file.
                src = run/'input'/'source'
                if self.kind != 'obj':
                    src = src/Path(self.form['source']).name
                self.reused_input = ((self.source,self.unit.get(),self.placed.get()),src)
        else:
            self.output_title.set('실행 중단')
            detail = (optional_json(run/'error.json') or {}).get('detail') or finished.get('reason')
            known = {'fixed base missing':'지정한 고정 부품을 찾지 못했습니다. 미리보기에서 부품을 선택해 주세요.',
                     'at least two distinct occurrences required':'부품이 한 개로 저장돼 있습니다. 부품 구분이 있는 STEP이나 부품별 OBJ가 필요합니다.',
                     'STEP units unknown':'STEP의 길이 단위를 읽지 못했습니다. 원본의 내보내기 설정을 확인해 주세요.'}
            self.set_text(known.get(detail,detail or '실행기가 결과를 남기기 전에 종료됐습니다.')+
                          '\n\n결과 폴더의 worker.log에서 실행 기록을 확인할 수 있습니다.')
        self.buttons()

    def reset_live(self):
        if self.live_timer is not None:
            self.root.after_cancel(self.live_timer)
        self.live_timer = self.live_frame = self.replay_next = None

    def update_frame(self):
        if not self.job:
            return
        folder = self.job/'run/live'
        window = read_window(folder)
        if window is None:
            return
        seq = window.latest if self.replay_next is None else max(window.first, self.replay_next)
        if self.busy and self.live_frame is not None and self.replay_next is None:
            other = 'stability' if self.live_frame['stage']=='path' else 'path'
            alternate = window.last_by_stage.get(other, 0)
            if self.live_frame['seq'] < alternate <= seq:
                seq = alternate
        if seq > window.latest:
            self.replay_next = None
            return
        if self.live_frame is None or self.live_frame['seq'] != seq:
            frame = read_frame(folder, seq, window.slots)
            if frame is None:
                return
            self.live_frame = frame
        if self.replay_next is not None:
            self.replay_next = seq+1

    def live_tick(self):
        self.live_timer = None
        self.update_frame()
        self.draw()
        if self.busy or self.replay_next is not None:
            self.live_timer = self.root.after(150 if self.replay_next is not None else 100, self.live_tick)

    def replay_frames(self):
        if self.busy or not self.job:
            return
        window = read_window(self.job/'run/live')
        if window:
            if self.live_timer is not None:
                self.root.after_cancel(self.live_timer)
            self.replay_next = window.first
            self.live_tick()

    def draw(self):
        if not hasattr(self,'canvas'):
            return
        w,h = self.canvas.winfo_width(),self.canvas.winfo_height()
        if w < 8 or h < 8:
            return
        angle = self.view.get()
        if self.live_frame:
            row = self.live_frame
            if self.replay_next is not None:
                source = '기록 재생'
            elif self.busy and time.time()-row['captured_at'] < 2.5:
                source = '실시간'
            else:
                source = '최근 관측'
            key = ('live',row['seq'],w,h,angle,source, self.loaded_as)
            if key == self.image_key:
                return
            try:
                photo = tk.PhotoImage(data=row['views'][angle], format='png')
            except tk.TclError:
                self.caption.set('장면을 읽는 중입니다.')
                return
            factor = min(1., (w-10)/photo.width(), (h-10)/photo.height())
            if factor < .98:
                scale = max(1, int(4*factor))
                photo = photo.subsample(2) if scale==2 else photo.zoom(scale).subsample(4)
            self.picture = photo
            self.canvas.delete('all')
            self.canvas.create_image(w/2,h/2,image=photo)
            self.caption_label.configure(wraplength=max(200,w-8))
            self.caption.set(describe(row,self.names,source))
            self.image_key = key
            return
        path = self.job/'run/input'/(angle+'.png') if self.job else None
        caption = '초기 조립 상태'
        if self.source == DEMO and (not path or not path.is_file()):
            path = DEMO.parent/(angle+'.png')
            caption = '3부품 예제 · 같은 STEP으로 만든 초기 조립 상태'
        readable = path and path.is_file()
        key = (str(path) if readable else None,w,h,angle)
        if key == self.image_key:
            return
        self.image_key = key
        self.canvas.delete('all')
        self.picture = None
        self.caption.set(caption + (' · '+('상면' if angle=='top' else '대각선') if readable else ''))
        if readable:
            try:
                original = tk.PhotoImage(file=str(path))
                factor = max(1, -(-original.width()//max(1,w-14)), -(-original.height()//max(1,h-14)))
                self.picture = original if factor==1 else original.subsample(factor,factor)
                self.canvas.create_image(w/2,h/2,image=self.picture)
                return
            except tk.TclError:
                self.image_key = None
        self.canvas.create_text(w/2,h/2,text='CAD를 읽으면 조립 형상이 표시됩니다.',fill=MUTED,font=(FONT,10))

    def open_artifact(self, what):
        if not self.job:
            return
        target = self.job if what=='folder' else self.job/'run/execution.mp4'
        try:
            os.startfile(str(local_path(target)))
        except (OSError,ValueError) as exc:
            messagebox.showwarning('열기',str(exc),parent=self.root)

    def last_job(self):
        if self.busy or not local_path(JOBS, allow_missing=True).is_dir():
            if not self.busy:
                messagebox.showinfo('최근 실행','아직 저장된 실행이 없습니다.',parent=self.root)
            return
        for path in sorted(local_path(JOBS).iterdir(),reverse=True):
            try:
                job = local_path(path)
                form = optional_json(job/'request.json')
                finished = optional_json(job/'exit.json')
            except (ValueError,OSError):
                continue
            if form and finished is not None:
                original = form.get('display_source',form['source'])
                try:
                    src = local_path(original)
                except (ValueError,OSError):
                    src = None
                if src is not None:
                    self.set_source(src)
                else:
                    self.source,self.kind,self.reused_input = None,None,None
                    self.filename.configure(text=Path(original).name)
                self.method.set(form['mode'] if form['mode']!='prepare' else 'gnn')
                self.unit.set(form.get('unit','단위 선택'))
                self.placed.set(form.get('placed',False))
                self.options()
                self.show_job(job, form)
                self.show_finished(finished)
                return
        messagebox.showinfo('최근 실행','아직 종료 기록이 없습니다. 진행 중인 계산은 계속됩니다.',parent=self.root)

    def close(self):
        if self.busy:
            if not messagebox.askyesno('실행 중', '창을 닫아도 시작한 계산은 설정한 한도까지 계속됩니다. 나중에 최근 실행 보기로 결과를 확인할 수 있습니다. 창을 닫을까요?',parent=self.root):
                return
        if self.timer:
            self.root.after_cancel(self.timer)
        self.reset_live()
        self.launcher.shutdown(wait=False)
        self.root.destroy()


def main():
    root = tk.Tk()
    app = PlannerWindow(root)
    if len(sys.argv)==2:
        app.set_source(sys.argv[1])
    root.mainloop()


if __name__ == '__main__':
    main()
