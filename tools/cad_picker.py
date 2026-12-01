"""CAD chooser scoped to local C and F directories; no drive discovery or linked folders."""
import os
from pathlib import Path
import stat
import tkinter as tk
from tkinter import messagebox, ttk

from caseplanner.desktop_job import local_path, source_details


def choose_cad(parent, current=''):
    window = tk.Toplevel(parent)
    window.title('조립체 선택')
    window.transient(parent)
    window.geometry('690x460')
    box = ttk.Frame(window, padding=16)
    box.pack(fill='both', expand=True)
    box.columnconfigure(0, weight=1)
    box.rowconfigure(2, weight=1)
    location = tk.StringVar()
    current_dir = [None]
    selected = []
    rows = {}
    bar = ttk.Frame(box)
    bar.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0,8))
    field = ttk.Entry(box, textvariable=location)
    field.grid(row=1, column=0, sticky='ew', pady=(0,8))
    tree = ttk.Treeview(box, columns=('kind',), selectmode='browse')
    tree.heading('#0', text='파일 또는 폴더')
    tree.heading('kind', text='형식')
    tree.column('kind', width=128, stretch=False)
    tree.grid(row=2, column=0, sticky='nsew')
    scroll = ttk.Scrollbar(box, command=tree.yview)
    scroll.grid(row=2, column=1, sticky='ns')
    tree.configure(yscrollcommand=scroll.set)
    bottom = ttk.Frame(box)
    bottom.grid(row=3, column=0, columnspan=2, sticky='ew', pady=(12,0))

    def visit(value, accept=False):
        try:
            path = local_path(value)
            if not path.is_dir() or accept:
                source_details(path)
                selected.append(path)
                window.destroy()
                return
            entries = []
            with os.scandir(path) as items:
                for item in items:
                    try:
                        info = item.stat(follow_symlinks=False)
                        if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                            continue
                        isdir = stat.S_ISDIR(info.st_mode)
                        ext = Path(item.name).suffix.lower()
                        if isdir or ext in ('.step','.stp','.json','.obj'):
                            entries.append((not isdir, item.name, '폴더' if isdir else ext[1:].upper()))
                    except OSError:
                        continue
            tree.delete(*tree.get_children())
            rows.clear()
            for _, name, kind in sorted(entries, key=lambda row:(row[0], row[1].casefold())):
                key = tree.insert('', 'end', text=name, values=(kind,))
                rows[key] = path/name
            current_dir[0] = path
            location.set(str(path))
        except (ValueError, OSError) as exc:
            messagebox.showwarning('CAD 위치 확인', str(exc), parent=window)

    def pick_row(event=None):
        keys = tree.selection()
        if keys:
            visit(rows[keys[0]])

    for label, dest in [('내 폴더', Path.home()), ('C 드라이브', Path('C:/')), ('F 드라이브', Path('F:/'))]:
        ttk.Button(bar, text=label, command=lambda dest=dest:visit(dest)).pack(side='left', padx=(0,5))
    ttk.Button(bar, text='상위 폴더', command=lambda:visit(current_dir[0].parent) if current_dir[0] else None).pack(side='right')
    ttk.Button(bottom, text='이 폴더의 OBJ 사용', command=lambda:visit(current_dir[0], True) if current_dir[0] else None).pack(side='left')
    ttk.Button(bottom, text='선택 항목 열기', command=pick_row).pack(side='right')
    tree.bind('<Double-1>', pick_row)
    tree.bind('<Return>', pick_row)
    field.bind('<Return>', lambda _:visit(location.get()))
    try:
        start = local_path(current) if current else local_path(Path.home())
    except (OSError, ValueError):
        start = Path('F:/')
    visit(start if start.is_dir() else start.parent)
    window.grab_set()
    window.wait_window()
    return selected[0] if selected else None
