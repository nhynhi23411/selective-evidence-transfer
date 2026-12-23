
# converts the artists drawn above into native, editable draw.io shapes (executed from make_overview.py)
import re, html
from matplotlib.colors import to_hex, to_rgba
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon, Circle
S = 20.0; PXPT = 3.86
X = lambda x: round(x * S, 1); Y = lambda y: round((Hh - y) * S, 1)
cells = []; nid = [1]
def new():
    nid[0] += 1; return f'c{nid[0]}'
def col(c):
    try:
        r = to_rgba(c)
    except Exception:
        return 'none'
    return 'none' if r[3] == 0 else to_hex(r[:3])
def sty(p):
    fc = col(p.get_facecolor()); ec = col(p.get_edgecolor()); lw = max(0.5, p.get_linewidth() * 1.4)
    d = f'fillColor={fc};strokeColor={ec};strokeWidth={lw:.1f};'
    ls = p.get_linestyle()
    if ls in ('--', 'dashed') or (isinstance(ls, tuple) and ls[1] is not None and ls != (0, None)): d += 'dashed=1;dashPattern=8 6;'
    a = p.get_alpha()
    if a: d += f'opacity={int(a*100)};'
    return d
def vtx(style, x, y, w, h, val=''):
    cells.append(f'<mxCell id="{new()}" value="{html.escape(val, quote=True)}" style="{style}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
def edge(pts, color, lw, arrow, dashed=False):
    st = f'edgeStyle=none;html=1;rounded=0;strokeColor={color};strokeWidth={lw:.1f};endArrow={"block" if arrow else "none"};endFill=1;startArrow=none;' + ('dashed=1;dashPattern=8 6;' if dashed else '')
    mid = ''.join(f'<mxPoint x="{X(a)}" y="{Y(b)}"/>' for a, b in pts[1:-1])
    arr = f'<Array as="points">{mid}</Array>' if mid else ''
    cells.append(f'<mxCell id="{new()}" style="{st}" edge="1" parent="1"><mxGeometry relative="1" as="geometry"><mxPoint x="{X(pts[0][0])}" y="{Y(pts[0][1])}" as="sourcePoint"/><mxPoint x="{X(pts[-1][0])}" y="{Y(pts[-1][1])}" as="targetPoint"/>{arr}</mxGeometry></mxCell>')
fronts = {(round(c[0], 3), round(c[1], 3), round(c[2], 3), round(c[3], 3)) for c in CUBES}
for p in ax.patches:
    if isinstance(p, FancyBboxPatch):
        r = float(p.get_boxstyle().rounding_size); w, h = p.get_width(), p.get_height()
        arc = min(50, int(100 * r / min(w, h)))
        vtx('rounded=1;whiteSpace=wrap;arcSize=%d;' % arc + sty(p), X(p.get_x()), Y(p.get_y() + h), X(w), round(h * S, 1))
    elif isinstance(p, Circle):
        (cx, cy), r = p.center, p.get_radius()
        vtx('ellipse;aspect=fixed;' + sty(p), X(cx - r), Y(cy + r), X(2 * r), X(2 * r))
    elif isinstance(p, Rectangle):
        if (round(p.get_x(), 3), round(p.get_y(), 3), round(p.get_width(), 3), round(p.get_height(), 3)) in fronts: continue
        vtx(sty(p), X(p.get_x()), Y(p.get_y() + p.get_height()), X(p.get_width()), round(p.get_height() * S, 1))
    elif isinstance(p, Polygon):
        xy = p.get_xy()[:4]
        if len(p.get_xy()) == 5 and abs(xy[0][0] - xy[2][0]) < 1e-6:  # diamond
            xs = [a for a, b in xy]; ys = [b for a, b in xy]
            vtx('rhombus;' + sty(p), X(min(xs)), Y(max(ys)), X(max(xs) - min(xs)), round((max(ys) - min(ys)) * S, 1))
    elif isinstance(p, FancyArrowPatch):
        (a, b) = p._posA_posB
        edge([a, b], col(p.get_edgecolor()), p.get_linewidth() * 1.4, True, dashed=p.get_linestyle() not in ('-', 'solid'))
for (x, y, w, h, d, fc, ec) in CUBES:
    vtx(f'shape=cube;whiteSpace=wrap;size={X(d)};darkOpacity=0.05;darkOpacity2=0.12;fillColor={col(fc)};strokeColor={col(ec)};strokeWidth=1.2;', X(x), Y(y + h + d), X(w + d), round((h + d) * S, 1))
for (x, y, w, h, fc, ec) in BARROWS:
    vtx(f'shape=singleArrow;arrowWidth=0.5;arrowSize=0.45;fillColor={col(fc)};strokeColor={col(ec)};strokeWidth=1;', X(x), Y(y + h), X(w), round(h * S, 1))
for (x0, x1, y0, y1, b64) in IMAGES:
    vtx('shape=image;verticalLabelPosition=bottom;labelBackgroundColor=default;verticalAlign=top;aspect=fixed;imageAspect=0;image=data:image/png,' + b64 + ';', X(x0), Y(y1), X(x1 - x0), round((y1 - y0) * S, 1))
for l in ax.lines:
    xs, ys = l.get_xdata(), l.get_ydata(); c = col(l.get_color())
    if l.get_linewidth() == 0 or c == 'none' or len(xs) < 2 or (len(set(xs)) == 1 and len(set(ys)) == 1): continue
    edge(list(zip(xs, ys)), c, l.get_linewidth() * 1.4, False, dashed=l.get_linestyle() not in ('-', 'solid'))
SUB = {r'\\leq': '≤', r'\\geq': '≥', r'\\leftarrow': '←', r'\\rightarrow': '→', r'\\oplus': '⊕', r'\\tau': 'τ', r'\\beta': 'β', r'\\delta': 'δ', r'\\max': 'max', r'\\ast': '*', r'\\hat y': 'ŷ', r'\\,': ' ', r'\\ ': ' ', r'\;': ' '}
def tex(t):
    def one(m):
        z = m.group(1)
        z = re.sub(r'\\mathrm\{([^}]*)\}', r'\1', z)
        for k, v in SUB.items(): z = z.replace(k.replace('\\\\', '\\'), v)
        z = re.sub(r'_\{([^}]*)\}', r'<sub>\1</sub>', z); z = re.sub(r'_(\w)', r'<sub>\1</sub>', z)
        z = z.replace('{', '').replace('}', '').replace('$', '').replace('\\', '')
        return z
    out = re.sub(r'\$([^$]*)\$', one, html.escape(t, quote=False).replace('&#x27;', "'"))
    return out.replace('\n', '<br>')
for t in ax.texts:
    s_ = t.get_text()
    if not s_.strip(): continue
    x, y = t.get_position(); fs = t.get_fontsize() * PXPT
    lines = s_.count('\n') + 1; w = max(len(l) for l in s_.split('\n')) * fs * 0.62 + 20; h = fs * 1.35 * lines + 8
    ha, va = t.get_ha(), t.get_va()
    px = X(x) - (w / 2 if ha == 'center' else 0 if ha == 'left' else w); py = Y(y) - h / 2
    st = f'text;html=1;whiteSpace=nowrap;fontSize={fs:.0f};fontFamily=Helvetica;align={ha};verticalAlign=middle;strokeColor=none;fillColor=none;fontColor={col(t.get_color())};'
    if t.get_fontstyle() == 'italic': st += 'fontStyle=2;'
    if t.get_fontweight() in ('bold', 700): st += 'fontStyle=1;'
    vtx(st, round(px, 1), round(py, 1), round(w, 1), round(h, 1), tex(s_))
xml = '<mxfile host="app.diagrams.net"><diagram name="Overview" id="ov"><mxGraphModel dx="1400" dy="800" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="%d" pageHeight="%d" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>%s</root></mxGraphModel></diagram></mxfile>' % (W * S, Hh * S, ''.join(cells))
import xml.dom.minidom as _md; _md.parseString(xml)
open(OUT / 'overview.drawio', 'w', encoding='utf8').write(xml); print('drawio cells', len(cells))
