"""Fig. 1, ISBI/MICCAI draw.io convention: a wide dashed group for the main chain with column
headers above and grey italic sub-captions below, then a row of dashed detail panels."""
import io, base64, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon, Circle
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Draw
R = Path(__file__).resolve().parent; OUT = R.parent / 'figures'
BLUE, BLUEF = '#1F5FA8', '#D6E6F7'
ORG,  ORGF  = '#C25A10', '#FBE2CA'
TEAL, TEALF = '#0E7C6B', '#D2EDE7'
INK, MUTED, GRAY, GRAYF, RED = '#1A1A1A', '#5E5E5E', '#9AA0A6', '#F4F5F7', '#C0202A'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'cm'})
W, Hh = 100.0, 27.8
fig = plt.figure(figsize=(7.2, 2.00), dpi=400)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, Hh); ax.axis('off')
CUBES, BARROWS, IMAGES = [], [], []

def group(x, y, w, h, name, fc='none', ec=GRAY, tc=MUTED):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.7', fc=fc, ec=ec, lw=.8, ls=(0, (4, 3)), zorder=1))
    ax.text(x + .8, y + h - .95, name, fontsize=4.3, style='italic', color=tc, ha='left', va='center', zorder=8)
def rbox(x, y, w, h, fc='white', ec=INK, lw=.7, r=.5, z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z))
def head(x, y, s, fs=4.2): ax.text(x, y, s, fontsize=fs, ha='center', va='bottom', color=INK, zorder=8)
def sub(x, y, s, fs=3.7):  ax.text(x, y, s, fontsize=fs, ha='center', va='top', color=MUTED, zorder=8)
def txt(x, y, s, fs=3.8, **k):
    k.setdefault('ha', 'center'); k.setdefault('va', 'center'); k.setdefault('zorder', 8); ax.text(x, y, s, fontsize=fs, **k)
def arrow(x0, y0, x1, y1, c=INK, lw=.75, ms=5.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=ms, color=c, lw=lw, shrinkA=0, shrinkB=0, zorder=5))
def line(xs, ys, c=INK, lw=.75, ls='-'):
    ax.plot(xs, ys, color=c, lw=lw, ls=ls, solid_joinstyle='miter', zorder=4)
def cuboid(x, y, w, h, d, fc, ec=INK):
    CUBES.append((x, y, w, h, d, fc, ec))
    ax.add_patch(Polygon([(x, y+h), (x+d, y+h+d), (x+w+d, y+h+d), (x+w, y+h)], fc=fc, ec=ec, lw=.45, alpha=.82, zorder=3))
    ax.add_patch(Polygon([(x+w, y), (x+w+d, y+d), (x+w+d, y+h+d), (x+w, y+h)], fc=fc, ec=ec, lw=.45, alpha=.62, zorder=3))
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=.55, zorder=3))
def slots(x, y, cov, n=13, cw=.52, h=1.3):
    for k in range(n):
        ax.add_patch(Rectangle((x+cw*k, y), cw*.86, h, fc=TEAL if k in cov else '#E4E7EB', ec=GRAY, lw=.22, zorder=4))
def tokens(x, y, n, fc, sz=1.05):
    for i in range(n): ax.add_patch(Rectangle((x, y+i*sz), sz, sz, fc=fc, ec=GRAY, lw=.25, zorder=4))
def circ(x, y, r, s, fc='white', ec=INK, fs=5.6):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=.75, zorder=6)); txt(x, y+.04, s, fs)
def stack(x, y, w, h, fc, ec, n=3, d=.55):
    for i in range(n-1, -1, -1): rbox(x+d*i, y+d*i, w, h, fc=fc, ec=ec, lw=.55, r=.3)

S = pd.read_csv(R/'summary.csv'); P = pd.read_csv(R/'per_drug.csv')
def val(proto, meth, col): return S[(S.protocol==proto) & (S.method==meth)][col].values[0]

# ==================== top group: main chain ====================
yc = 20.0
group(.6, 13.9, 98.8, 13.4, 'Selective evidence transfer: a frozen evidence channel, an inference-time admission rule, and a response model', fc='#FCFDFE')

# -- drug
img = Draw.MolToImage(Chem.MolFromSmiles('CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1'), size=(400, 300))
head(5.6, yc + 4.3, 'unseen drug $d$')
rbox(1.6, yc - 3.4, 8.0, 7.5, fc='white', ec=GRAY, lw=.55, r=.35)
ax.imshow(np.asarray(img), extent=[1.9, 9.3, yc - 3.2, yc + 3.9], aspect='auto', zorder=4); ax.set_xlim(0, W); ax.set_ylim(0, Hh)
buf = io.BytesIO(); img.save(buf, 'PNG'); IMAGES.append((1.9, 9.3, yc - 3.2, yc + 3.9, base64.b64encode(buf.getvalue()).decode()))
sub(5.6, yc - 3.9, 'labels held out')
arrow(9.9, yc, 11.5, yc)

# -- BindingDB
head(17.0, yc + 4.3, 'BindingDB match')
for i, (lab, nt) in enumerate([('Tanimoto $.93$', '12 targets'), ('Tanimoto $.91$', '7 targets'), ('Tanimoto $.90$', '3 targets')]):
    rbox(11.9, yc + 1.8 - 1.95*i, 10.2, 1.55, fc=GRAYF, ec=GRAY, lw=.5, r=.25)
    txt(15.6, yc + 2.58 - 1.95*i, lab, 3.4); txt(20.6, yc + 2.58 - 1.95*i, nt, 3.0, color=MUTED)
sub(17.0, yc - 3.9, 'IC50 $<$ 1605 nM counts')
arrow(22.4, yc, 23.7, yc)

# -- encoders
head(29.8, yc + 4.3, 'frozen encoders')
for j in range(3):
    cuboid(23.9 + 1.35*j, yc + .6, 1.1, 2.4, .45, BLUEF, BLUE)
    cuboid(23.9 + 1.35*j, yc - 3.1, 1.1, 2.4, .45, ORGF, ORG)
txt(25.6, yc + 3.75, 'MolFormer-XL', 2.9, va='bottom'); txt(25.6, yc - 3.5, 'ESM-2', 2.9, va='top')
line([28.6, 29.5, 29.5], [yc + 1.8, yc + 1.8, yc]); line([28.6, 29.5], [yc - 1.9, yc - 1.9])
line([29.5, 29.5], [yc - 1.9, yc]); arrow(29.5, yc, 30.4, yc)
cuboid(30.6, yc - 2.0, 2.5, 3.8, .65, GRAYF, GRAY); txt(31.8, yc - .1, 'pair\nenc.', 3.1, linespacing=1.1)
txt(31.8, yc + 2.7, 'IC50 head', 2.7, color=MUTED)
txt(29.0, yc - 4.5, 'frozen encoders; pair encoder trained on IC50', 3.7, va='top', color=MUTED)

# -- evidence
head(41.2, yc + 4.3, 'pathway evidence $e_{d,k}$, $c_{d,k}$')
arrow(34.4, yc, 35.4, yc)
for i, (nm, cov, q) in enumerate([('sorafenib', set(range(9)), 9), ('sunitinib', {2,3,4,6,9,10}, 6), ('tamoxifen', {5}, 1)]):
    yy = yc + 1.5 - 1.85*i
    slots(35.6, yy, cov); txt(42.6, yy + .65, nm, 3.2, ha='left'); txt(47.6, yy + .65, f'$q{{=}}{q}$', 3.1, color=MUTED, ha='left')
sub(41.2, yc - 3.9, '13 slots; $q(d)=\\sum_k c_{d,k}$')

# -- support rule
head(57.0, yc + 4.3, 'support rule, Eq. (4)')
arrow(49.9, yc, 51.4, yc)
ax.add_patch(Polygon([(56.2, yc + 2.6), (60.4, yc), (56.2, yc - 2.6), (52.0, yc)], fc='#FDF6EE', ec=INK, lw=.8, zorder=4))
txt(56.2, yc, '$q(d)\\leq\\tau$ ?', 3.8)
sub(56.2, yc - 3.6, '$\\tau=\\max_{\\mathrm{train}}q(d)$')
rbox(62.2, yc + 1.1, 7.2, 2.5, fc=TEALF, ec=TEAL, lw=.65); txt(65.8, yc + 2.35, 'admit $e,c$', 3.5, color='#0d4f46')
rbox(62.2, yc - 3.6, 7.2, 2.5, fc=GRAYF, ec=GRAY, lw=.65); txt(65.8, yc - 2.35, '$e,c\\leftarrow 0$', 3.5, color=MUTED)
line([60.6, 61.4, 61.4], [yc, yc + 2.35, yc + 2.35], TEAL, .8); arrow(61.2, yc + 2.35, 62.0, yc + 2.35, TEAL, .8)
line([60.6, 61.4, 61.4], [yc, yc - 2.35, yc - 2.35], ORG, .8);  arrow(61.2, yc - 2.35, 62.0, yc - 2.35, ORG, .8)
txt(61.9, yc + 3.9, 'yes', 3.2, color=TEAL); txt(61.9, yc - 4.3, 'no', 3.2, color=ORG)

# -- fusion
head(81.0, yc + 4.3, 'gated fusion, Eq. (2)-(3)')
line([69.6, 70.6, 70.6], [yc + 2.35, yc + 2.35, yc]); line([69.6, 70.6], [yc - 2.35, yc - 2.35])
line([70.6, 70.6], [yc - 2.35, yc]); arrow(70.6, yc, 71.8, yc)
for j, fc in enumerate([BLUEF, TEALF, ORGF, '#DDD4EC', '#D7E9CE']):
    tokens(71.5 + 1.25*j, yc + .3, 3, fc, .95)
txt(73.7, yc + 3.5, '$s_k$, $e_{d,k}$, $\\bar d$, $|s_k{-}e_{d,k}|$, $c_{d,k}$', 2.8, va='bottom', color=MUTED)
rbox(78.6, yc + 1.4, 5.2, 2.0, fc=ORGF, ec=ORG, lw=.6, r=.35); txt(81.2, yc + 2.4, 'MLP $g$', 3.2)
arrow(77.4, yc + 2.4, 78.4, yc + 2.4, GRAY, .55, ms=3.5)
line([72.0, 72.0, 77.4], [yc + 3.3, yc + 2.4, yc + 2.4], GRAY, .55)
circ(85.6, yc + 2.4, 1.0, '$\\sigma$', 'white', INK, 3.6)
arrow(83.9, yc + 2.4, 84.5, yc + 2.4, lw=.6, ms=3.5)
circ(85.6, yc, 1.0, '$a_k$', 'white', INK, 3.2)
arrow(85.6, yc + 1.3, 85.6, yc + 1.1, lw=.6, ms=3.5)
line([85.6, 85.6], [yc + 1.4, yc + 1.1], GRAY, .55)
txt(87.6, yc + 1.2, '$\\times c_{d,k}$', 2.9, color=MUTED, ha='left')
circ(88.6, yc, 1.1, '$+$', BLUEF, BLUE, 5.6)
arrow(86.7, yc, 87.4, yc, lw=.6); txt(87.0, yc - 1.4, '$\\beta W_e$', 3.0)
line([74.2, 74.2], [yc + .2, yc - 1.0]); line([74.2, 88.6, 88.6], [yc - 1.0, yc - 1.0, yc - 1.1])
arrow(88.6, yc - 1.2, 88.6, yc - 1.1, lw=.6, ms=3.5)
tokens(90.6, yc - .5, 3, '#C6D9F1', .95); txt(91.1, yc - 1.3, '$h_k$', 3.0)
arrow(89.8, yc, 90.5, yc, lw=.6)
sub(79.0, yc - 3.4, 'gate output is masked by coverage $c_{d,k}$')

# -- response backbone, inline at the end of the chain
head(95.6, yc + 4.3, 'response')
arrow(92.6, yc, 93.3, yc, lw=.6)
Pn = [(94.0, yc + 1.5), (95.7, yc + 2.0), (97.1, yc + 1.2),
      (94.3, yc - 1.3), (96.0, yc - 1.9), (97.3, yc - .9)]
for a, b in [(0,1),(1,2),(0,3),(3,4),(4,5),(1,4),(2,5),(0,4)]:
    line([Pn[a][0], Pn[b][0]], [Pn[a][1], Pn[b][1]], GRAY, .45)
for n, (a, b) in enumerate(Pn):
    ax.add_patch(Circle((a, b), .52, fc=BLUEF if n < 3 else ORGF, ec=BLUE if n < 3 else ORG, lw=.42, zorder=5))
sub(95.6, yc - 3.4, 'graph, readout, $\\hat y$')

# -- response




# ==================== bottom panels ====================
group(.6, .9, 32.4, 11.9, 'How the admission threshold is set', fc='#FEF7F0', ec=ORG, tc='#8A3F08')
txt(16.8, 9.9, r'$\tau=\max_{d\in S_{\mathrm{train}}} q(d)$, then admit $d$ iff $0<q(d)\leq\tau$', 3.3, color=INK)
lad = [('training drugs', 6, False), ('the unseen drug', 9, True)]
lx = 7.4
for n, (nm, q, hi) in enumerate(lad):
    yy = 7.5 - 2.5 * n
    col, fcol = (ORG, ORGF) if hi else (BLUE, BLUEF)
    txt(lx - .6, yy, nm, 3.1, ha='right', color=col)
    for k in range(13):
        on = k < q
        ax.add_patch(Rectangle((lx + .82*k, yy - .52), .66, 1.04,
                               fc=fcol if on else '#E6E8EB', ec=col if on else '#D2D5D9', lw=.32, zorder=4))
    txt(lx + 11.3, yy, 'highest coverage\nseen in training' if not hi else 'coverage beyond\nanything in training',
        2.8, ha='left', color=MUTED, linespacing=1.25)
line([lx + .82*6 - .08, lx + .82*6 - .08], [2.4, 8.5], RED, .8, ls=(0, (3, 2)))
txt(lx + .82*6 - .35, 8.9, r'$\tau$', 3.8, color=RED, ha='right')
ax.add_patch(FancyArrowPatch((lx + .82*6 + .1, 3.3), (lx + .82*9 - .15, 3.3), arrowstyle='<->',
                             mutation_scale=4.0, color=RED, lw=.6, zorder=6))
txt(lx + .82*7.5, 2.3, 'the excess that triggers rejection', 2.9, color=RED)
txt(16.8, 1.25, 'the rule reads coverage alone, never a label or a score', 3.0, color=MUTED)

group(34.0, .9, 30.4, 11.9, 'Two reference comparisons', fc='#F2FAF8', ec=TEAL, tc='#0A5C50')
rbox(35.4, 7.5, 8.8, 2.5, fc=BLUEF, ec=BLUE, lw=.55); txt(39.8, 8.75, 'evidence on', 3.2)
txt(45.4, 8.75, '$-$', 5.0)
rbox(46.6, 7.5, 10.2, 2.5, fc=GRAYF, ec=GRAY, lw=.55); txt(51.7, 8.75, 'independent\nno-evidence model', 2.9, linespacing=1.15)
txt(58.0, 8.75, '$=$', 5.0); txt(59.4, 8.75, r'$U_{\mathrm{train}}$', 3.8, color=TEAL, ha='left')
rbox(35.4, 3.5, 8.8, 2.5, fc=BLUEF, ec=BLUE, lw=.55); txt(39.8, 4.75, 'evidence on', 3.2)
txt(45.4, 4.75, '$-$', 5.0)
rbox(46.6, 3.5, 10.2, 2.5, fc=GRAYF, ec=GRAY, lw=.55); txt(51.7, 4.75, 'same checkpoint,\n$e=0$', 2.9, linespacing=1.15)
txt(58.0, 4.75, '$=$', 5.0); txt(59.4, 4.75, r'$U_{\mathrm{off}}$', 3.8, color=TEAL, ha='left')
txt(49.2, 2.0, 'the difference is the shift of the shared backbone', 3.1, color=MUTED)

group(65.4, .9, 34.0, 11.9, 'How utility is audited', fc='#F4F8FD', ec=BLUE, tc='#17487F')
# two protocols feeding one per-drug audit
for n, (nm, sub1) in enumerate([('held-out-drug', '4 drug-disjoint folds'),
                                ('scaffold-disjoint', 'Bemis-Murcko splits')]):
    yy = 8.3 - 2.3 * n
    rbox(67.0, yy - .95, 11.4, 1.9, fc=BLUEF, ec=BLUE, lw=.55, r=.3)
    txt(72.7, yy + .28, nm, 3.1)
    txt(72.7, yy - .48, sub1, 2.7, color=MUTED)
line([78.6, 80.0, 80.0], [8.3, 8.3, 7.15], GRAY, .6)
line([78.6, 80.0], [6.0, 6.0], GRAY, .6); line([80.0, 80.0], [6.0, 7.15], GRAY, .6)
arrow(80.0, 7.3, 80.0, 7.15, GRAY, .6, ms=4)
rbox(81.0, 6.2, 7.6, 2.1, fc=TEALF, ec=TEAL, lw=.6, r=.3)
txt(84.8, 7.55, 'per-drug $U(d)$', 3.1, color='#0d4f46')
txt(84.8, 6.75, 'for every drug', 2.7, color=MUTED)
arrow(88.8, 7.25, 89.8, 7.25, lw=.6)
for n, lab in enumerate(['mean', 'worst', 'harm count $H_\\delta$']):
    yy = 8.3 - 1.05 * n
    ax.add_patch(Rectangle((90.2, yy - .22), .38, .44, fc=TEAL, ec='none', zorder=6))
    txt(91.0, yy, lab, 2.9, ha='left', color=INK)
line([67.0, 97.8], [4.55, 4.55], GRAY, .5, ls=(0, (2, 2)))
txt(82.4, 3.75, 'a method is judged by the drug it serves worst,', 3.1, color=INK)
txt(82.4, 2.75, 'not by the average over drugs', 3.1, color=INK)
txt(82.4, 1.4, 'so a single damaged drug cannot hide behind a gain elsewhere', 2.9, color=MUTED)

fig.savefig(OUT/'overview.png', dpi=400); fig.savefig(OUT/'overview.pdf'); print('ok')
exec(open(R/'to_drawio.py', encoding='utf8').read())
