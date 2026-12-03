"""Manual review / pruning GUI for generated ConfusingAmazon edit images.

One image at a time: the original product photo on the left, the generated
confusion edit on the right, and the edit sidecar's title / point / prompt
below it.

Keys
----
    Left / Right     previous / next image
    X                prune the current image (move it to ``pruned/``)
    R                restore the current image, or the most recently pruned one
    Home / End       first / last image
    Esc / Q          save the position and quit

Pruned files are never deleted. Both the PNG and its same-named ``.json``
sidecar are moved to ``<root>/pruned/<same relative path>``; the per-item
``source.jpg`` and ``item_meta.json`` always stay in place. Restoring moves
both files back. Images that were pruned earlier are still listed (read back
from ``pruned/``) so they can be restored later; they carry a badge.

The traversal order is a natural sort over the relative path of every image
under ``--root``. The last viewed path is stored in
``<root>/.pruner_state.json`` and restored on the next launch unless
``--no-resume`` is passed.

Examples
--------
    # default: data/processed/amr-home-v1/ConfusingAmazon/flux3_edit/pilot_batch
    python src/data/Amazon2023/ConfusingAmazon/Pruner/prune_review.py

    python src/data/Amazon2023/ConfusingAmazon/Pruner/prune_review.py \
        --root data/processed/amr-home-v1/ConfusingAmazon/flux3_edit/pilot_batch

    # print the review order without opening a window
    python src/data/Amazon2023/ConfusingAmazon/Pruner/prune_review.py --list
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import tkinter as tk
from tkinter import font as tkfont

from PIL import Image, ImageOps, ImageTk

PRUNED_DIR_NAME = 'pruned'
STATE_FILE_NAME = '.pruner_state.json'
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
SIDECAR_EXT = '.json'

# Palette (dark, low-glare for long review sessions).
BG = '#101114'
PANEL = '#181a1f'
PANEL_ALT = '#20232a'
CANVAS_BG = '#09090b'
BORDER = '#2c3038'
FG = '#e8eaed'
MUTED = '#9aa0a6'
ACCENT = '#7aa2f7'
OK = '#51cf66'
WARN = '#ffa94d'
DANGER = '#ff6b6b'


# ---------------------------------------------------------------------------
# Data model and filesystem helpers
# ---------------------------------------------------------------------------

@dataclass
class Entry:
    """One generated image, either still in place or moved to pruned/."""

    relpath: Path
    pruned: bool = False
    missing: bool = False

    @property
    def key(self) -> str:
        return self.relpath.as_posix()

    def refresh(self, data_root: Path, pruned_root: Path) -> None:
        """Re-read the on-disk state (files can be moved outside the app)."""
        original = data_root / self.relpath
        pruned = pruned_root / self.relpath
        original_exists = original.is_file()
        pruned_exists = pruned.is_file()
        self.missing = not original_exists and not pruned_exists
        # If both copies exist, prefer the original and leave the pruned copy
        # for the user to resolve; pruning will refuse to overwrite it.
        self.pruned = pruned_exists and not original_exists


def natural_key(value: str) -> tuple:
    """Sort key that orders 2 before 10 and keeps paths stable."""
    parts = re.split(r'(\d+)', value)
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in parts
    )


def _has_item_context(image_path: Path, item_dir: Path) -> bool:
    """True if the image looks like a generated edit with an item folder.

    Keeps stray images (e.g. compare_final.png in a parent folder) out of the
    review list when --root points higher than a batch folder.
    """
    if image_path.with_suffix(SIDECAR_EXT).is_file():
        return True
    if (item_dir / 'item_meta.json').is_file():
        return True
    try:
        return next(item_dir.glob('source.*')).is_file()
    except (StopIteration, OSError):
        return False


def scan_entries(data_root: Path, pruned_dir_name: str = PRUNED_DIR_NAME) -> list[Entry]:
    """Collect review entries, unioning originals and already-pruned files."""
    pruned_root = data_root / pruned_dir_name
    found: dict[str, Entry] = {}

    for path in data_root.rglob('*'):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        if path.stem.casefold() == 'source':
            continue
        rel = path.relative_to(data_root)
        if rel.parts and rel.parts[0].casefold() == pruned_dir_name.casefold():
            continue
        item_dir = data_root / rel.parent
        if not _has_item_context(path, item_dir):
            continue
        found[rel.as_posix()] = Entry(relpath=rel, pruned=False)

    if pruned_root.is_dir():
        for path in pruned_root.rglob('*'):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            if path.stem.casefold() == 'source':
                continue
            rel = path.relative_to(pruned_root)
            key = rel.as_posix()
            if key in found:
                continue  # original wins; the duplicate stays visible there
            item_dir = data_root / rel.parent
            if not _has_item_context(path, item_dir):
                continue
            found[key] = Entry(relpath=rel, pruned=True)

    return sorted(found.values(), key=lambda entry: natural_key(entry.key))


def find_source(data_root: Path, entry: Entry) -> Optional[Path]:
    """Locate the item's source image (normally source.jpg)."""
    item_dir = data_root / entry.relpath.parent
    exact = item_dir / 'source.jpg'
    if exact.is_file():
        return exact
    try:
        return next(
            path for path in sorted(item_dir.glob('source.*'))
            if path.is_file()
        )
    except (StopIteration, OSError):
        return None


def find_sidecar(data_root: Path, pruned_root: Path, entry: Entry) -> Optional[Path]:
    rel_json = entry.relpath.with_suffix(SIDECAR_EXT)
    for base in (data_root, pruned_root):
        candidate = base / rel_json
        if candidate.is_file():
            return candidate
    return None


def load_metadata(data_root: Path, pruned_root: Path, entry: Entry) -> dict:
    """Read title / point / prompt from the sidecar, falling back to item_meta."""
    info = {
        'title': '',
        'point': '',
        'attribute_type': '',
        'prompt': '',
        'sidecar': None,
        'warning': '',
    }

    sidecar = find_sidecar(data_root, pruned_root, entry)
    if sidecar is None:
        info['warning'] = '缺少同名 sidecar JSON'
    else:
        info['sidecar'] = sidecar
        try:
            data = json.loads(sidecar.read_text(encoding='utf-8'))
            if not isinstance(data, dict):
                raise ValueError('sidecar 不是 JSON 对象')
            for key in ('title', 'point', 'attribute_type', 'prompt'):
                value = data.get(key)
                info[key] = '' if value is None else str(value)
        except Exception as exc:  # noqa: BLE001 - show the error in the UI
            info['warning'] = f'无法读取 sidecar：{exc}'

    if not info['title']:
        item_meta = data_root / entry.relpath.parent / 'item_meta.json'
        try:
            data = json.loads(item_meta.read_text(encoding='utf-8'))
            if isinstance(data, dict):
                info['title'] = str(data.get('title') or '')
        except (OSError, ValueError, TypeError):
            pass

    return info


def load_pil(path: Optional[Path]) -> Optional[Image.Image]:
    if path is None:
        return None
    try:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)
            return image.convert('RGB')
    except Exception as exc:  # noqa: BLE001 - a broken image should not kill the app
        print(f'[prune_review] cannot open {path}: {exc}', file=sys.stderr)
        return None


def prune_entry(data_root: Path, pruned_root: Path, relpath: Path) -> bool:
    """Move an image and its sidecar to pruned/. Returns True if a JSON moved."""
    source = data_root / relpath
    destination = pruned_root / relpath
    if not source.is_file():
        raise FileNotFoundError(f'原图不存在：{source}')
    if destination.exists():
        raise FileExistsError(f'pruned 中已存在同名文件：{destination}')

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(destination))

    sidecar_moved = False
    sidecar_source = source.with_suffix(SIDECAR_EXT)
    sidecar_destination = destination.with_suffix(SIDECAR_EXT)
    if sidecar_source.is_file() and not sidecar_destination.exists():
        shutil.move(str(sidecar_source), str(sidecar_destination))
        sidecar_moved = True

    return sidecar_moved


def restore_entry(data_root: Path, pruned_root: Path, relpath: Path) -> bool:
    """Move an image and its sidecar back. Returns True if a JSON moved."""
    source = pruned_root / relpath
    destination = data_root / relpath
    if not source.is_file():
        raise FileNotFoundError(f'pruned 中的原文件不存在：{source}')
    if destination.exists():
        raise FileExistsError(f'原目录中已存在同名文件：{destination}')

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(destination))

    sidecar_moved = False
    sidecar_source = source.with_suffix(SIDECAR_EXT)
    sidecar_destination = destination.with_suffix(SIDECAR_EXT)
    if sidecar_source.is_file() and not sidecar_destination.exists():
        shutil.move(str(sidecar_source), str(sidecar_destination))
        sidecar_moved = True

    return sidecar_moved


# ---------------------------------------------------------------------------
# Resume state
# ---------------------------------------------------------------------------

def load_state(state_path: Path) -> dict:
    try:
        data = json.loads(state_path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_state(state_path: Path, state: dict) -> None:
    """Write the state atomically so a kill mid-write cannot corrupt it."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = state_path.with_name(state_path.name + '.tmp')
    temporary.write_text(
        json.dumps(state, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    os.replace(temporary, state_path)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

def configure_fonts(tk_root: tk.Tk) -> str:
    families = set(tkfont.families(tk_root))
    if 'Microsoft YaHei UI' in families:
        family = 'Microsoft YaHei UI'
    elif 'Segoe UI' in families:
        family = 'Segoe UI'
    else:
        family = 'TkDefaultFont'
    for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont'):
        try:
            tkfont.nametofont(name).configure(family=family, size=10)
        except tk.TclError:
            pass
    return family


def apply_geometry(tk_root: tk.Tk, spec: str) -> None:
    match = re.fullmatch(r'\s*(\d+)x(\d+)\s*', spec)
    if not match:
        tk_root.geometry(spec)
        return
    width, height = int(match.group(1)), int(match.group(2))
    screen_w = tk_root.winfo_screenwidth()
    screen_h = tk_root.winfo_screenheight()
    width = max(900, min(width, screen_w - 60))
    height = max(620, min(height, screen_h - 100))
    x = max(0, (screen_w - width) // 2)
    y = max(0, (screen_h - height) // 2 - 20)
    tk_root.geometry(f'{width}x{height}+{x}+{y}')


class PrunerApp:
    def __init__(
        self,
        tk_root: tk.Tk,
        data_root: Path,
        pruned_root: Path,
        entries: list[Entry],
        state_path: Path,
        state: dict,
        start_index: int,
        geometry: str,
    ) -> None:
        self.tk_root = tk_root
        self.data_root = data_root
        self.pruned_root = pruned_root
        self.entries = entries
        self.state_path = state_path
        self.index = start_index
        self.last_pruned_key: Optional[str] = (
            state.get('last_pruned_relpath') or None
        )
        self.font_family = configure_fonts(tk_root)

        self._left_pil: Optional[Image.Image] = None
        self._right_pil: Optional[Image.Image] = None
        self._left_photo: Optional[ImageTk.PhotoImage] = None
        self._right_photo: Optional[ImageTk.PhotoImage] = None
        self._render_job: Optional[str] = None

        tk_root.title(f'ConfusingAmazon Pruner — {data_root.name}')
        tk_root.configure(bg=BG)
        tk_root.minsize(900, 620)
        apply_geometry(tk_root, geometry)
        tk_root.protocol('WM_DELETE_WINDOW', self.quit)
        tk_root.grid_rowconfigure(1, weight=1)
        tk_root.grid_columnconfigure(0, weight=1)

        self._build_ui()
        self._bind_keys()
        self._show_index(start_index, save=False)

    # -- layout ------------------------------------------------------------

    def _build_ui(self) -> None:
        family = self.font_family

        top = tk.Frame(self.tk_root, bg=PANEL, padx=16, pady=10)
        top.grid(row=0, column=0, sticky='ew')
        top.grid_columnconfigure(1, weight=1)

        self.pos_label = tk.Label(
            top, text='', bg=PANEL, fg=FG, font=(family, 11, 'bold'),
        )
        self.pos_label.grid(row=0, column=0, sticky='w')

        self.badge = tk.Label(
            top, text='', bg=OK, fg=BG, padx=10, pady=2,
            font=(family, 9, 'bold'),
        )
        self.badge.grid(row=0, column=1, sticky='w', padx=(12, 0))

        self.path_label = tk.Label(
            top, text='', bg=PANEL, fg=MUTED, font=(family, 10),
        )
        self.path_label.grid(row=0, column=2, sticky='e')

        self.count_label = tk.Label(
            top, text='', bg=PANEL, fg=MUTED, font=(family, 10),
        )
        self.count_label.grid(row=0, column=3, sticky='e', padx=(18, 0))

        body = tk.Frame(self.tk_root, bg=BG)
        body.grid(row=1, column=0, sticky='nsew', padx=14, pady=(10, 6))
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1, uniform='pane')
        body.grid_columnconfigure(1, weight=1, uniform='pane')

        left = tk.Frame(body, bg=BG)
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 7))
        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)

        self.left_header = tk.Label(
            left, text='原始图', bg=BG, fg=MUTED, anchor='w',
            font=(family, 9), padx=2,
        )
        self.left_header.grid(row=0, column=0, sticky='ew', pady=(0, 5))

        self.left_canvas = tk.Canvas(
            left, bg=CANVAS_BG, bd=0, highlightthickness=1,
            highlightbackground=BORDER, takefocus=0,
        )
        self.left_canvas.grid(row=1, column=0, sticky='nsew')
        self.left_canvas.bind('<Configure>', self._on_canvas_configure)

        right = tk.Frame(body, bg=BG)
        right.grid(row=0, column=1, sticky='nsew', padx=(7, 0))
        right.grid_rowconfigure(1, weight=1)
        right.grid_columnconfigure(0, weight=1)

        self.right_header = tk.Label(
            right, text='混淆图', bg=BG, fg=MUTED, anchor='w',
            font=(family, 9), padx=2,
        )
        self.right_header.grid(row=0, column=0, sticky='ew', pady=(0, 5))

        self.right_canvas = tk.Canvas(
            right, bg=CANVAS_BG, bd=0, highlightthickness=1,
            highlightbackground=BORDER, takefocus=0,
        )
        self.right_canvas.grid(row=1, column=0, sticky='nsew')
        self.right_canvas.bind('<Configure>', self._on_canvas_configure)

        meta_frame = tk.Frame(
            right, bg=PANEL_ALT, bd=0, highlightthickness=1,
            highlightbackground=BORDER,
        )
        meta_frame.grid(row=2, column=0, sticky='ew', pady=(8, 0))
        meta_frame.grid_columnconfigure(0, weight=1)

        self.meta_text = tk.Text(
            meta_frame, height=8, wrap='word', bg=PANEL_ALT, fg=FG,
            bd=0, padx=12, pady=9, relief='flat', insertwidth=0,
            highlightthickness=0, takefocus=0, cursor='arrow',
            font=(family, 10), spacing1=1, spacing3=3,
        )
        self.meta_text.grid(row=0, column=0, sticky='ew')
        self.meta_text.tag_configure(
            'label', foreground=ACCENT, font=(family, 9, 'bold'),
        )
        self.meta_text.tag_configure(
            'value', foreground=FG, font=(family, 10),
        )
        self.meta_text.tag_configure(
            'warning', foreground=DANGER, font=(family, 10, 'bold'),
        )
        self.meta_text.tag_configure(
            'muted', foreground=MUTED, font=(family, 9),
        )
        self.meta_text.configure(state='disabled')
        self.meta_text.bind('<MouseWheel>', self._on_meta_wheel)

        footer = tk.Frame(self.tk_root, bg=PANEL, padx=16, pady=8)
        footer.grid(row=2, column=0, sticky='ew')
        footer.grid_columnconfigure(0, weight=1)

        self.msg_label = tk.Label(
            footer, text='', bg=PANEL, fg=MUTED, anchor='w',
            font=(family, 9),
        )
        self.msg_label.grid(row=0, column=0, sticky='w')

        help_label = tk.Label(
            footer,
            text='←/→ 上一张/下一张    X 剔除    R 恢复    Home/End 首尾    Esc/Q 退出',
            bg=PANEL, fg=MUTED, anchor='e', font=(family, 9),
        )
        help_label.grid(row=0, column=1, sticky='e')

    def _bind_keys(self) -> None:
        self.tk_root.bind('<Left>', lambda event: self.navigate(-1))
        self.tk_root.bind('<Right>', lambda event: self.navigate(1))
        self.tk_root.bind('<Home>', lambda event: self.jump(0))
        self.tk_root.bind('<End>', lambda event: self.jump(len(self.entries) - 1))
        self.tk_root.bind('<KeyPress>', self._on_key)

    def _on_key(self, event: tk.Event) -> Optional[str]:
        key = (event.char or '').lower()
        if key == 'x':
            self.prune_current()
            return 'break'
        if key == 'r':
            self.restore_current()
            return 'break'
        if key == 'q' or event.keysym == 'Escape':
            self.quit()
            return 'break'
        return None

    # -- navigation / state ------------------------------------------------

    def _show_index(self, index: int, save: bool = True) -> None:
        self.index = max(0, min(index, len(self.entries) - 1))
        entry = self.entries[self.index]
        entry.refresh(self.data_root, self.pruned_root)
        self._load_images(entry)
        self._load_metadata(entry)
        self._update_header()
        self._render_soon()
        if save:
            self._save_state()

    def navigate(self, delta: int) -> None:
        target = self.index + delta
        if target < 0:
            self._flash('已经是第一张', MUTED)
            return
        if target >= len(self.entries):
            self._flash('已经是最后一张', MUTED)
            return
        self._flash('', MUTED)
        self._show_index(target)

    def jump(self, index: int) -> None:
        if index == self.index:
            return
        self._flash('', MUTED)
        self._show_index(index)

    def _save_state(self) -> None:
        entry = self.entries[self.index]
        state = {
            'version': 1,
            'last_relpath': entry.key,
            'last_index': self.index,
            'last_pruned_relpath': self.last_pruned_key,
            'updated_at': now_iso(),
        }
        try:
            save_state(self.state_path, state)
        except OSError as exc:
            self._flash(f'无法写入进度文件：{exc}', DANGER)

    def _index_of(self, key: str) -> Optional[int]:
        for index, entry in enumerate(self.entries):
            if entry.key == key:
                return index
        return None

    # -- image / metadata loading -----------------------------------------

    def _load_images(self, entry: Entry) -> None:
        source = find_source(self.data_root, entry)
        self._left_pil = load_pil(source)
        if self._left_pil is not None:
            self.left_header.config(
                text=(
                    f'原始图 · {source.name} · '
                    f'{self._left_pil.width}×{self._left_pil.height}'
                ),
            )
        else:
            self.left_header.config(text='原始图 · 未找到 source.*')

        target = (
            self.pruned_root / entry.relpath
            if entry.pruned
            else self.data_root / entry.relpath
        )
        self._right_pil = load_pil(target)
        if self._right_pil is not None:
            suffix = '（已剔除）' if entry.pruned else ''
            self.right_header.config(
                text=(
                    f'混淆图 · {entry.relpath.name} · '
                    f'{self._right_pil.width}×{self._right_pil.height}{suffix}'
                ),
            )
        else:
            self.right_header.config(text=f'混淆图 · {entry.relpath.name} · 未找到文件')

    def _load_metadata(self, entry: Entry) -> None:
        info = load_metadata(self.data_root, self.pruned_root, entry)
        title = info['title'] or '（无标题）'
        point = info['point'] or '—'
        attribute = info['attribute_type']
        point_line = f'{point}    [{attribute}]' if attribute else point
        prompt = info['prompt'] or '（无 prompt）'

        text = self.meta_text
        text.configure(state='normal')
        text.delete('1.0', 'end')
        text.insert('end', 'Title\n', 'label')
        text.insert('end', title + '\n', 'value')
        text.insert('end', 'Point\n', 'label')
        text.insert('end', point_line + '\n', 'value')
        text.insert('end', 'Prompt\n', 'label')
        text.insert('end', prompt + '\n', 'value')
        if info['warning']:
            text.insert('end', info['warning'] + '\n', 'warning')
        text.configure(state='disabled')
        text.yview_moveto(0)

    def _update_header(self) -> None:
        entry = self.entries[self.index]
        total = len(self.entries)
        pruned_count = sum(1 for item in self.entries if item.pruned)

        self.pos_label.config(text=f'第 {self.index + 1} / {total} 张')
        if entry.missing:
            badge_text, badge_bg, badge_fg = '文件缺失', DANGER, BG
        elif entry.pruned:
            badge_text, badge_bg, badge_fg = '已剔除', WARN, BG
        else:
            badge_text, badge_bg, badge_fg = '待核查', OK, BG
        self.badge.config(text=badge_text, bg=badge_bg, fg=badge_fg)

        parts = entry.relpath.parts
        shown = '/'.join(parts[-3:]) if len(parts) > 3 else entry.key
        self.path_label.config(text=shown)
        self.count_label.config(text=f'已剔除 {pruned_count} 张')

    # -- rendering ---------------------------------------------------------

    def _on_canvas_configure(self, _event: tk.Event) -> None:
        self._render_soon(delay_ms=90)

    def _render_soon(self, delay_ms: int = 20) -> None:
        if self._render_job is not None:
            try:
                self.tk_root.after_cancel(self._render_job)
            except tk.TclError:
                pass
        self._render_job = self.tk_root.after(delay_ms, self._render_images)

    def _render_images(self) -> None:
        self._render_job = None
        self._draw(self.left_canvas, self._left_pil, 'left')
        self._draw(self.right_canvas, self._right_pil, 'right')

    def _draw(
        self,
        canvas: tk.Canvas,
        image: Optional[Image.Image],
        side: str,
    ) -> None:
        canvas.delete('all')
        width = canvas.winfo_width()
        height = canvas.winfo_height()
        if width <= 4 or height <= 4:
            return

        if image is None:
            message = (
                '找不到原始图 source.*'
                if side == 'left'
                else '找不到混淆图'
            )
            canvas.create_text(
                width // 2, height // 2, text=message, fill=MUTED,
                font=(self.font_family, 11),
            )
            if side == 'left':
                self._left_photo = None
            else:
                self._right_photo = None
            return

        max_size = (max(1, width - 20), max(1, height - 20))
        scaled = ImageOps.contain(
            image, max_size, method=Image.Resampling.LANCZOS,
        )
        photo = ImageTk.PhotoImage(scaled, master=self.tk_root)
        canvas.create_image(
            width / 2, height / 2, image=photo, anchor='center',
        )
        if side == 'left':
            self._left_photo = photo
        else:
            self._right_photo = photo

    def _on_meta_wheel(self, event: tk.Event) -> str:
        self.meta_text.yview_scroll(int(-event.delta / 120), 'units')
        return 'break'

    # -- actions -----------------------------------------------------------

    def prune_current(self) -> None:
        entry = self.entries[self.index]
        entry.refresh(self.data_root, self.pruned_root)
        if entry.missing:
            self._flash('文件缺失，无法剔除', DANGER)
            return
        if entry.pruned:
            self._flash('当前已是剔除状态；按 R 可恢复', WARN)
            return

        try:
            sidecar_moved = prune_entry(
                self.data_root, self.pruned_root, entry.relpath,
            )
        except Exception as exc:  # noqa: BLE001 - report and keep reviewing
            self._flash(f'剔除失败：{exc}', DANGER)
            return

        entry.refresh(self.data_root, self.pruned_root)
        self.last_pruned_key = entry.key
        sidecar_note = '（含 sidecar）' if sidecar_moved else ''
        message = f'已剔除 {entry.relpath.name}{sidecar_note} → pruned/'

        if self.index + 1 < len(self.entries):
            self._show_index(self.index + 1)
        else:
            self._show_index(self.index)
        self._flash(message, WARN)

    def restore_current(self) -> None:
        entry = self.entries[self.index]
        entry.refresh(self.data_root, self.pruned_root)
        if entry.pruned:
            self._restore(entry, jump=False)
            return

        # Undo the most recent prune even though x auto-advanced.
        if self.last_pruned_key:
            index = self._index_of(self.last_pruned_key)
            if index is not None:
                candidate = self.entries[index]
                candidate.refresh(self.data_root, self.pruned_root)
                if candidate.pruned:
                    self._restore(candidate, jump=True)
                    return

        self._flash('当前图像未被剔除；没有可恢复的最近图像', MUTED)

    def _restore(self, entry: Entry, jump: bool) -> None:
        try:
            sidecar_moved = restore_entry(
                self.data_root, self.pruned_root, entry.relpath,
            )
        except Exception as exc:  # noqa: BLE001 - report and keep reviewing
            self._flash(f'恢复失败：{exc}', DANGER)
            return

        if self.last_pruned_key == entry.key:
            self.last_pruned_key = None
        target_index = self.index
        if jump:
            found = self._index_of(entry.key)
            if found is not None:
                target_index = found

        self._show_index(target_index)
        sidecar_note = '（含 sidecar）' if sidecar_moved else ''
        self._flash(f'已恢复 {entry.relpath.name}{sidecar_note}', OK)

    def _flash(self, message: str, color: str) -> None:
        self.msg_label.config(text=message, fg=color)

    def quit(self) -> None:
        try:
            self._save_state()
        finally:
            self.tk_root.destroy()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def default_data_root() -> Path:
    # <repo>/src/data/Amazon2023/ConfusingAmazon/Pruner/prune_review.py
    repo_root = Path(__file__).resolve().parents[5]
    return (
        repo_root
        / 'data'
        / 'processed'
        / 'amr-home-v1'
        / 'ConfusingAmazon'
        / 'flux3_edit'
        / 'pilot_batch'
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Review generated ConfusingAmazon images: source left, edit right; '
            'arrow keys navigate, X prunes (moves to pruned/), R restores.'
        ),
    )
    parser.add_argument(
        '--root', type=Path, default=default_data_root(),
        help=(
            'batch folder to review (default: '
            'data/processed/amr-home-v1/ConfusingAmazon/flux3_edit/pilot_batch)'
        ),
    )
    parser.add_argument(
        '--pruned-dir', default=PRUNED_DIR_NAME,
        help=f'name of the pruned folder inside --root (default: {PRUNED_DIR_NAME})',
    )
    parser.add_argument(
        '--state-file', type=Path, default=None,
        help=(
            'resume-state path (default: <root>/'
            f'{STATE_FILE_NAME})'
        ),
    )
    parser.add_argument(
        '--start', type=int, default=None,
        help='1-based image index to start at; overrides the saved position',
    )
    parser.add_argument(
        '--no-resume', action='store_true',
        help='ignore the saved position (new progress is still saved)',
    )
    parser.add_argument(
        '--geometry', default='1500x940',
        help='window size as WIDTHxHEIGHT (default: 1500x940)',
    )
    parser.add_argument(
        '--list', action='store_true',
        help='print the review order and pruned status, then exit',
    )
    return parser


def resolve_start(args: argparse.Namespace, entries: list[Entry], state: dict) -> int:
    start = 0
    if args.start is not None:
        start = args.start - 1
    elif state:
        last_relpath = state.get('last_relpath')
        if isinstance(last_relpath, str):
            for index, entry in enumerate(entries):
                if entry.key == last_relpath:
                    start = index
                    break
        else:
            last_index = state.get('last_index')
            if isinstance(last_index, int):
                start = last_index
    return max(0, min(start, len(entries) - 1))


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    data_root = args.root.expanduser().resolve()
    if not data_root.is_dir():
        print(f'error: --root is not a directory: {data_root}', file=sys.stderr)
        return 2

    pruned_root = data_root / args.pruned_dir
    entries = scan_entries(data_root, args.pruned_dir)
    if not entries:
        print(f'error: no reviewable images under {data_root}', file=sys.stderr)
        return 1

    pruned_count = sum(1 for entry in entries if entry.pruned)
    print(
        f'{len(entries)} image(s) under {data_root} '
        f'({pruned_count} pruned, {len(entries) - pruned_count} pending)',
    )

    if args.list:
        for index, entry in enumerate(entries, start=1):
            status = 'pruned' if entry.pruned else 'pending'
            print(f'{index:5d}  {status:8s}  {entry.key}')
        return 0

    state_path = (
        args.state_file.expanduser()
        if args.state_file is not None
        else data_root / STATE_FILE_NAME
    )
    state = {} if args.no_resume else load_state(state_path)
    start_index = resolve_start(args, entries, state)

    if state and args.start is None and not args.no_resume:
        saved = state.get('last_relpath')
        if saved:
            print(f'resuming at {entries[start_index].key}')
    elif args.start is not None:
        print(f'starting at {entries[start_index].key}')
    else:
        print(f'starting at {entries[start_index].key}')

    if sys.platform == 'win32':
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001 - cosmetic only
            pass

    tk_root = tk.Tk()
    app = PrunerApp(
        tk_root=tk_root,
        data_root=data_root,
        pruned_root=pruned_root,
        entries=entries,
        state_path=state_path,
        state=state,
        start_index=start_index,
        geometry=args.geometry,
    )
    try:
        tk_root.mainloop()
    finally:
        final_entry = entries[app.index]
        final_pruned = sum(1 for entry in entries if entry.pruned)
        print(
            f'stopped at {app.index + 1}/{len(entries)}: {final_entry.key} '
            f'({final_pruned} pruned total)',
        )

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
