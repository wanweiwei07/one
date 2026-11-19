"""KING JIM TEPRA PRO label printer (SR5900P): print text labels from Python.

    from one.drivers.tepra import Tepra
    tepra = Tepra()                     # the 'KING JIM SR5900P' queue
    tepra.print('主要（直連）')           # Japanese: BIZ UDGothic
    tepra.print('采样相机')               # Chinese: Microsoft YaHei
    tepra.print('Hub A', copies=2)      # English: Arial
    tepra.tape_mm                       # 12.0 (the loaded tape)

A label is drawn as a bitmap and printed through the Windows driver queue
(GDI), its length fit to the text. The loaded tape, which picks the
driver's paper, is read from KING JIM's Web Print Service
(``http://localhost:29108/api/printer``, installed with TEPRA Label Editor
SPC10; only its read-only routes are used).

The font follows the language (:data:`FONTS`): kana -> Japanese; CJK all
in GB2312 (simplified Chinese's set) -> Chinese, else Japanese (連, 単 are
not in it); no CJK -> English. Pass ``lang`` (or ``font``) when the guess
is wrong -- a text of kanji common to both reads as Chinese.
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageWin

PRINTER = 'KING JIM SR5900P'
API = 'http://localhost:29108/api/printer'
_FONT_DIR = r'C:\Windows\Fonts'
FONTS = {  # lang: (regular, bold), files in _FONT_DIR
    'ja': ('BIZ-UDGothicR.ttc', 'BIZ-UDGothicB.ttc'),  # Morisawa, ~TEPRA app's TBGothic
    'zh': ('msyh.ttc', 'msyhbd.ttc'),
    'en': ('arial.ttf', 'arialbd.ttf'),
}


def _get(route, printer=None, timeout=20, busy_wait=120):
    """GET ``route``; while the printer is busy (printing: 404, errcode 100)
    asked again, for up to ``busy_wait`` s."""
    url = f'{API}/{route}'
    if printer is not None:
        url += '/' + urllib.parse.quote(printer)
    end = time.monotonic() + busy_wait
    while True:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.loads(r.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode('utf-8', 'replace')
            if '"errcode":100' not in body or time.monotonic() > end:
                raise RuntimeError(f'{url}: HTTP {exc.code} {body}') from None
        time.sleep(0.5)


def printers():
    """The TEPRA printers the Web Print Service sees."""
    return [p['printerName'] for p in _get('')]


def guess_lang(text):
    """'ja', 'zh' or 'en' for ``text`` (see the module doc)."""
    if any('\u3040' <= c <= '\u30ff' or '\uff66' <= c <= '\uff9f' for c in text):
        return 'ja'
    cjk = [c for c in text if '\u4e00' <= c <= '\u9fff']
    if not cjk:
        return 'en'
    try:
        ''.join(cjk).encode('gb2312')
        return 'zh'
    except UnicodeEncodeError:
        return 'ja'


def font_path(lang, bold=False):
    return f'{_FONT_DIR}\\{FONTS[lang][1 if bold else 0]}'


def render(text, height_px, font, em_px, line_gap=0.15):
    """``text`` (lines split on ``\\n``), black on white, as an 'L' image
    ``height_px`` tall, font em ``em_px``: the lines' block centred, each
    line as tall as a full-height glyph (国), so a blank line keeps its
    place ('\\nabc': abc in the lower half); cropped tight left / right."""
    lines = text.split('\n')
    n = len(lines)
    face = ImageFont.truetype(font, int(em_px))
    _, top, _, bottom = face.getbbox('国', anchor='ls')  # top < 0: above
    line_h = bottom - top
    step = line_h + line_gap * em_px
    y0 = (height_px - (n * line_h + (n - 1) * line_gap * em_px)) / 2
    pad = int(em_px)
    width = max(int(face.getlength(l)) for l in lines) + 2 * pad
    img = Image.new('L', (width, height_px), 255)
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((pad, y0 + i * step - top), line, font=face, fill=0,
                  anchor='ls')
    cols = np.flatnonzero((np.asarray(img) < 128).any(0))
    if cols.size == 0:
        return Image.new('L', (1, height_px), 255)
    return img.crop((cols[0], 0, cols[-1] + 1, height_px))


class Tepra:
    """A TEPRA on this PC's Windows driver queue ``printer``."""

    def __init__(self, printer=PRINTER):
        self.printer = printer
        self._tapes = None

    # ---- status (Web Print Service, read only) ------------------------------

    @property
    def online(self):
        return bool(_get('onlinestatus', self.printer)['online'])

    @property
    def status(self):
        """``tapeID`` (the driver's paper code), ``status``, ``error`` (0:
        none), ..."""
        return _get('lwstatus', self.printer)

    @property
    def tapes(self):
        """The driver's tapes, ``{tapeID: info}`` (``width`` in 0.1 mm)."""
        if self._tapes is None:
            self._tapes = {t['tapeID']: t for t in
                           _get('info', self.printer)['tapeList']}
        return self._tapes

    @property
    def tape_mm(self):
        """The loaded tape's width (mm), None when there is none."""
        tape = self.tapes.get(self.status['tapeID'])
        return None if tape is None else tape['width'] / 10

    # ---- printing -----------------------------------------------------------

    def _paper(self, tape_mm):
        """The driver's paper code for ``tape_mm`` (None: the loaded tape)."""
        if tape_mm is None:
            paper = self.status['tapeID']
            if paper not in self.tapes:
                raise RuntimeError(f'{self.printer}: no tape loaded '
                                   f'(tapeID {paper})')
            return paper
        import win32con
        import win32print
        names = win32print.DeviceCapabilities(self.printer, '', win32con.DC_PAPERNAMES)
        codes = win32print.DeviceCapabilities(self.printer, '', win32con.DC_PAPERS)
        paper = dict(zip(names, codes)).get(f'{int(tape_mm)}mmテープ')
        if paper is None:
            raise ValueError(f'{self.printer}: no {tape_mm} mm tape in the driver')
        return paper

    def _dc(self, paper, length_01mm):
        import win32con
        import win32gui
        import win32print
        import win32ui
        h = win32print.OpenPrinter(self.printer)
        try:
            dm = win32print.GetPrinter(h, 2)['pDevMode']
        finally:
            win32print.ClosePrinter(h)
        dm.PaperSize = paper
        dm.PaperLength = int(length_01mm)
        dm.Orientation = win32con.DMORIENT_LANDSCAPE
        dm.Fields |= (win32con.DM_PAPERSIZE | win32con.DM_PAPERLENGTH |
                      win32con.DM_ORIENTATION)
        return win32ui.CreateDCFromHandle(
            win32gui.CreateDC('WINSPOOL', self.printer, dm))

    def print(self, text, lang=None, font=None, bold=False, size_pt=23,
              margin_mm=4.0, length_mm=None, tape_mm=None, copies=1,
              dry_run=False):
        """Print ``text`` (``\\n`` for lines), one label per copy.

        lang:      'ja' / 'zh' / 'en' (BIZ UDGothic / Microsoft YaHei / Arial),
                   guessed from the text when None; ``font``: a font file,
                   overrides it
        bold:      the bold face (default regular, like the TEPRA app)
        size_pt:   the font size (pt, as in the TEPRA app; 23 pt = 8.1 mm),
                   shrunk when the lines do not fit the tape
        margin_mm: blank tape before and after the text
        length_mm: the label's length, fixed (the text centred); None: fit
        tape_mm:   the tape width, when the Web Print Service is not there
                   to read it; None: the loaded tape
        dry_run:   print nothing, return the label as it would be

        Returns the label's bitmap ('L', printer pixels, tape across rows).
        """
        import win32con
        paper = self._paper(tape_mm)
        if font is None:
            font = font_path(lang or guess_lang(text), bold)
        dc = self._dc(paper, 400)
        dpi = dc.GetDeviceCaps(win32con.LOGPIXELSX)
        height = dc.GetDeviceCaps(win32con.VERTRES)
        dc.DeleteDC()
        n = text.count('\n') + 1
        em = min(size_pt / 72 * dpi, height / (n + 0.15 * (n - 1)))
        img = render(text, height, font, em)
        width = img.width + 2 * int(round(margin_mm / 25.4 * dpi))
        if length_mm is not None:
            width = max(width, int(round(length_mm / 25.4 * dpi)))
        label = Image.new('L', (width, height), 255)
        label.paste(img, ((width - img.width) // 2, 0))
        if dry_run:
            return label

        dc = self._dc(paper, round(width / dpi * 254))
        page_w = dc.GetDeviceCaps(win32con.HORZRES)
        x = (page_w - img.width) // 2
        dib = ImageWin.Dib(img.convert('RGB'))
        for _ in range(copies):
            dc.StartDoc(text.replace('\n', ' '))
            dc.StartPage()
            dib.draw(dc.GetHandleOutput(), (x, 0, x + img.width, height))
            dc.EndPage()
            dc.EndDoc()
        dc.DeleteDC()
        return label


if __name__ == '__main__':
    tepra = Tepra()
    print('printers:', printers())
    print('online:', tepra.online, ' tape:', tepra.tape_mm, 'mm')
    for t in ['主要（直連）', '采样相机', 'Hub A']:
        print(t, '->', guess_lang(t))
