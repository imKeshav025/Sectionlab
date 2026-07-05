"""
SectionLab v1.0 — Professional Section Analysis Software
Python + PyQt6 + NumPy + Matplotlib

A professional structural engineering desktop application for:
 - Cross-section property analysis
 - Elastic / Plastic / Principal / Stress analysis
 - Interactive visualization with real-time updates
 - Shear centre, bending stress, shear flow

Usage:
    python3 SectionLab.py
"""

import sys
import math
import numpy as np
from scipy import integrate

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QDoubleSpinBox, QSlider, QPushButton, QComboBox,
    QGroupBox, QGridLayout, QSplitter, QScrollArea, QFrame,
    QTabWidget, QCheckBox, QStatusBar, QSizePolicy, QSpacerItem,
    QToolBar, QButtonGroup, QToolButton
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QSize
from PyQt6.QtGui import QFont, QColor, QPalette, QIcon, QAction

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.figure import Figure
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D


# ══════════════════════════════════════════════════════════════════════════════
# COLOUR PALETTE
# ══════════════════════════════════════════════════════════════════════════════

DARK = {
    'bg':       '#0d1117',
    'panel':    '#161b22',
    'panel2':   '#1c2129',
    'border':   '#30363d',
    'accent':   '#58a6ff',
    'accent2':  '#1f6feb',
    'green':    '#3fb950',
    'orange':   '#d29922',
    'red':      '#f85149',
    'purple':   '#bc8cff',
    'teal':     '#39d0d8',
    'text':     '#e6edf3',
    'text2':    '#8b949e',
    'text3':    '#484f58',
}

CANVAS_BG   = '#0a0e14'
SECTION_CLR = '#1f6feb'
SECTION_ALPHA = 0.45
CENTROID_CLR  = '#f85149'
SHEAR_CLR     = '#bc8cff'
PRINCIPAL1    = '#58a6ff'
PRINCIPAL2    = '#3fb950'
ELASTIC_NA    = '#58a6ff'
PLASTIC_NA    = '#d29922'
TENSION_CLR   = '#2563eb'
COMPRESS_CLR  = '#f85149'


# ══════════════════════════════════════════════════════════════════════════════
# SECTION GEOMETRY ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class SectionGeometry:
    """Defines polygon vertices for each section type (in mm)."""

    @staticmethod
    def rectangle(w, h):
        return np.array([[-w/2,-h/2],[w/2,-h/2],[w/2,h/2],[-w/2,h/2]])

    @staticmethod
    def hollow_rectangle(w, h, t):
        outer = [[-w/2,-h/2],[w/2,-h/2],[w/2,h/2],[-w/2,h/2]]
        wi, hi = w-2*t, h-2*t
        inner = [[-wi/2,-hi/2],[wi/2,-hi/2],[wi/2,hi/2],[-wi/2,hi/2]]
        return {'type':'hollow_rect','outer':np.array(outer),'inner':np.array(inner)}

    @staticmethod
    def circle(r):
        return {'type':'circle','r':r}

    @staticmethod
    def hollow_circle(ro, ri):
        return {'type':'annulus','ro':ro,'ri':ri}

    @staticmethod
    def i_section(h, bf, tf, tw):
        hh, bh = h/2, bf/2
        return np.array([
            [-bh,-hh],[bh,-hh],[bh,-(hh-tf)],
            [tw/2,-(hh-tf)],[tw/2,(hh-tf)],
            [bh,(hh-tf)],[bh,hh],[-bh,hh],
            [-bh,(hh-tf)],[-tw/2,(hh-tf)],
            [-tw/2,-(hh-tf)],[-bh,-(hh-tf)]
        ])

    @staticmethod
    def t_section(h, bf, tf, tw):
        hh = h/2
        return np.array([
            [-bf/2,-hh],[bf/2,-hh],[bf/2,-(hh-tf)],
            [tw/2,-(hh-tf)],[tw/2,hh],[-tw/2,hh],
            [-tw/2,-(hh-tf)],[-bf/2,-(hh-tf)]
        ])

    @staticmethod
    def c_section(h, bf, tf, tw):
        hh = h/2
        return np.array([
            [0,-hh],[bf,-hh],[bf,-(hh-tf)],
            [tw,-(hh-tf)],[tw,(hh-tf)],
            [bf,(hh-tf)],[bf,hh],[0,hh]
        ])

    @staticmethod
    def angle(l1, l2, t):
        pts = np.array([[0,0],[t,0],[t,l2-t],[l1,l2-t],[l1,l2],[0,l2]], dtype=float)
        pts[:,0] -= t/2
        pts[:,1] -= l2/2
        return pts


# ══════════════════════════════════════════════════════════════════════════════
# SECTION PROPERTIES CALCULATOR (NumPy/SciPy powered)
# ══════════════════════════════════════════════════════════════════════════════

class SectionProperties:
    """
    Computes all section properties analytically using Green's theorem
    for polygons, and closed-form formulae for circles.
    """

    def __init__(self):
        self.A = 0.0
        self.Cx = 0.0
        self.Cy = 0.0
        self.Ix = 0.0
        self.Iy = 0.0
        self.Ixy = 0.0
        self.I1 = 0.0
        self.I2 = 0.0
        self.theta_p = 0.0
        self.rx = 0.0
        self.ry = 0.0
        self.Zx = 0.0
        self.Zy = 0.0
        self.Zpx = 0.0
        self.Zpy = 0.0
        self.sfx = 0.0
        self.sfy = 0.0
        self.pna_y = 0.0
        self.scx = 0.0
        self.scy = 0.0
        self.perimeter = 0.0
        self.Ixg = 0.0
        self.Iyg = 0.0
        self.Ixyg = 0.0
        self.ymax = 0.0
        self.ymin = 0.0
        self.xmax = 0.0
        self.xmin = 0.0

    @staticmethod
    def _polygon_props(pts):
        """Green's theorem integration for polygon centroid and MOI."""
        n = len(pts)
        A = Cx = Cy = Ix = Iy = Ixy = perim = 0.0
        for i in range(n):
            x0, y0 = pts[i]
            x1, y1 = pts[(i+1) % n]
            cross = x0*y1 - x1*y0
            A    += cross
            Cx   += (x0+x1)*cross
            Cy   += (y0+y1)*cross
            Ix   += (y0**2 + y0*y1 + y1**2)*cross
            Iy   += (x0**2 + x0*x1 + x1**2)*cross
            Ixy  += (x0*y1 + 2*x0*y0 + 2*x1*y1 + x1*y0)*cross
            perim += math.hypot(x1-x0, y1-y0)

        A  /= 2.0
        if abs(A) < 1e-12:
            return dict(A=0,Cx=0,Cy=0,Ix=0,Iy=0,Ixy=0,perim=0)

        Cx /= (6*A); Cy /= (6*A)
        Ix  = abs(Ix/12.0)
        Iy  = abs(Iy/12.0)
        Ixy = Ixy/24.0

        # Shift to centroidal axes
        A  = abs(A)
        Ix -= A * Cy**2
        Iy -= A * Cx**2
        Ixy-= A * Cx*Cy
        return dict(A=A, Cx=Cx, Cy=Cy,
                    Ix=abs(Ix), Iy=abs(Iy), Ixy=Ixy, perim=perim)

    def compute(self, geom, section_type, params, rotation_deg=0.0):
        """Main entry: compute all properties from geometry."""
        # ── Raw geometric properties ─────────────────────────────────────────
        if isinstance(geom, np.ndarray):
            p = self._polygon_props(geom)
            self.A, self.Cx, self.Cy = p['A'], p['Cx'], p['Cy']
            self.Ix, self.Iy, self.Ixy = p['Ix'], p['Iy'], p['Ixy']
            self.perimeter = p['perim']
            all_pts = geom

        elif isinstance(geom, dict):
            gt = geom['type']
            if gt == 'hollow_rect':
                po = self._polygon_props(geom['outer'])
                pi = self._polygon_props(geom['inner'])
                self.A   = po['A'] - pi['A']
                self.Cx  = (po['A']*po['Cx'] - pi['A']*pi['Cx']) / self.A
                self.Cy  = (po['A']*po['Cy'] - pi['A']*pi['Cy']) / self.A
                self.Ix  = po['Ix'] - pi['Ix']
                self.Iy  = po['Iy'] - pi['Iy']
                self.Ixy = po['Ixy'] - pi['Ixy']
                self.perimeter = po['perim'] + pi['perim']
                all_pts = geom['outer']

            elif gt == 'circle':
                r = geom['r']
                self.A, self.Cx, self.Cy = math.pi*r**2, 0.0, 0.0
                self.Ix = self.Iy = math.pi*r**4/4.0
                self.Ixy = 0.0
                self.perimeter = 2*math.pi*r
                all_pts = None

            elif gt == 'annulus':
                ro, ri = geom['ro'], geom['ri']
                self.A = math.pi*(ro**2 - ri**2)
                self.Cx = self.Cy = 0.0
                self.Ix = self.Iy = math.pi*(ro**4 - ri**4)/4.0
                self.Ixy = 0.0
                self.perimeter = 2*math.pi*(ro+ri)
                all_pts = None

        # ── Extents (for elastic moduli) ─────────────────────────────────────
        self._compute_extents(geom, params, section_type)

        # ── Radii of gyration ────────────────────────────────────────────────
        if self.A > 0:
            self.rx = math.sqrt(self.Ix / self.A)
            self.ry = math.sqrt(self.Iy / self.A)
        else:
            self.rx = self.ry = 0.0

        # ── Elastic section moduli ───────────────────────────────────────────
        self.Zx = self.Ix / max(abs(self.ymax), abs(self.ymin), 1e-12)
        self.Zy = self.Iy / max(abs(self.xmax), abs(self.xmin), 1e-12)

        # ── Principal axes (Mohr's circle) ───────────────────────────────────
        avg  = (self.Ix + self.Iy) / 2.0
        diff = (self.Ix - self.Iy) / 2.0
        R    = math.sqrt(diff**2 + self.Ixy**2)
        self.I1 = avg + R
        self.I2 = avg - R
        if abs(self.Ix - self.Iy) < 1e-10 and abs(self.Ixy) < 1e-10:
            self.theta_p = 0.0
        else:
            self.theta_p = math.degrees(0.5 * math.atan2(-self.Ixy, (self.Ix-self.Iy)/2.0))

        # ── Global rotated properties ────────────────────────────────────────
        tr = math.radians(rotation_deg)
        c2, s2 = math.cos(2*tr), math.sin(2*tr)
        self.Ixg  = avg + diff*c2 - self.Ixy*s2
        self.Iyg  = avg - diff*c2 + self.Ixy*s2
        self.Ixyg = diff*s2 + self.Ixy*c2

        # ── Plastic analysis ─────────────────────────────────────────────────
        self._compute_plastic(section_type, params)

        # ── Shear centre ─────────────────────────────────────────────────────
        self._compute_shear_centre(section_type, params)

    def _compute_extents(self, geom, params, section_type):
        h  = params.get('h', params.get('r_o',100)*2)
        w  = params.get('w', params.get('b_f', params.get('r_o',100)*2))
        Cy = self.Cy
        Cx = self.Cx
        self.ymax =  h/2 - Cy
        self.ymin = -h/2 - Cy
        self.xmax =  w/2 - Cx
        self.xmin = -w/2 - Cx

    def _compute_plastic(self, section_type, p):
        """Closed-form plastic modulus for common sections."""
        Zpx = Zpy = pna_y = 0.0
        t = p.get('t',10)

        if section_type == 'rect':
            w,h = p['w'], p['h']
            Zpx = w*h**2/4.0
            Zpy = h*w**2/4.0
            pna_y = self.Cy

        elif section_type == 'hollow_rect':
            w,h,t2 = p['w'],p['h'],p.get('t',10)
            wi,hi = w-2*t2, h-2*t2
            Zpx = (w*h**2 - wi*hi**2)/4.0
            Zpy = (h*w**2 - hi*wi**2)/4.0
            pna_y = self.Cy

        elif section_type == 'circle':
            r = p['r_o']
            Zpx = Zpy = 4*r**3/3.0
            pna_y = self.Cy

        elif section_type == 'hollow_circle':
            ro,ri = p['r_o'],p['r_i']
            Zpx = Zpy = 4*(ro**3 - ri**3)/3.0
            pna_y = self.Cy

        elif section_type == 'isection':
            h,bf,tf,tw = p['h'],p['b_f'],p['t_f'],p['t_w']
            hw = h - 2*tf
            Zpx = bf*tf*(h-tf) + tw*hw**2/4.0
            Zpy = tf*bf**2/2.0 + hw*tw**2/4.0
            pna_y = self.Cy

        elif section_type == 'tsection':
            h,bf,tf,tw = p['h'],p['b_f'],p['t_f'],p['t_w']
            # PNA found by equating areas above/below
            A_flange = bf * tf
            A_web    = (h - tf) * tw
            A_total  = A_flange + A_web
            A_half   = A_total / 2.0
            if A_flange >= A_half:
                y_pna = -h/2 + A_half/bf
            else:
                y_pna = -h/2 + tf + (A_half - A_flange)/tw
            pna_y = y_pna
            # Plastic modulus: first moment of area about PNA
            # (simplified)
            Zpx = bf*tf*abs(-h/2+tf/2 - pna_y) + tw*(h-tf)*abs(-h/2+tf+(h-tf)/2 - pna_y)
            Zpy = tf*bf**2/2.0 + (h-tf)*tw**2/4.0

        elif section_type == 'csection':
            h,bf,tf,tw = p['h'],p['b_f'],p['t_f'],p['t_w']
            hw = h - 2*tf
            Zpx = bf*tf*(h-tf) + tw*hw**2/4.0
            Zpy = 2*tf*bf**2/4.0 + hw*tw**2/4.0
            pna_y = self.Cy

        elif section_type == 'angle':
            l1,l2,t2 = p['l1'],p['l2'],p.get('t',10)
            Zpx = self.A * abs(self.ymax) / 2.0
            Zpy = self.A * abs(self.xmax) / 2.0
            pna_y = self.Cy

        else:
            Zpx = self.A * abs(self.ymax) * 0.5
            Zpy = self.A * abs(self.xmax) * 0.5
            pna_y = self.Cy

        self.Zpx   = Zpx
        self.Zpy   = Zpy
        self.pna_y = pna_y
        self.sfx   = Zpx/self.Zx if self.Zx > 1e-12 else 0.0
        self.sfy   = Zpy/self.Zy if self.Zy > 1e-12 else 0.0

    def _compute_shear_centre(self, section_type, p):
        """Approximate shear centre for common open sections."""
        scx, scy = self.Cx, self.Cy

        if section_type == 'csection':
            bf,tf,tw,h = p['b_f'],p['t_f'],p['t_w'],p['h']
            hw = h - 2*tf
            bf_e = bf - tw/2.0
            denom = hw*tw + 6*tf*bf_e
            e = 3*tf*bf_e**2/denom if denom > 1e-12 else 0
            scx = self.Cx - e   # outside web

        elif section_type == 'angle':
            t2 = p.get('t', 10)
            scx = self.Cx - t2/2
            scy = self.Cy + t2/2

        elif section_type in ('isection','tsection'):
            scx, scy = self.Cx, self.Cy  # at centroid (doubly-sym or T)

        self.scx = scx
        self.scy = scy

    # ── Convenience converters ────────────────────────────────────────────────
    def A_cm2(self):   return self.A    * 1e-2
    def Ix_cm4(self):  return self.Ix   * 1e-4
    def Iy_cm4(self):  return self.Iy   * 1e-4
    def Ixy_cm4(self): return self.Ixy  * 1e-4
    def I1_cm4(self):  return self.I1   * 1e-4
    def I2_cm4(self):  return self.I2   * 1e-4
    def Ixg_cm4(self): return self.Ixg  * 1e-4
    def Iyg_cm4(self): return self.Iyg  * 1e-4
    def rx_cm(self):   return self.rx   * 0.1
    def ry_cm(self):   return self.ry   * 0.1
    def Zx_cm3(self):  return self.Zx   * 1e-3
    def Zy_cm3(self):  return self.Zy   * 1e-3
    def Zpx_cm3(self): return self.Zpx  * 1e-3
    def Zpy_cm3(self): return self.Zpy  * 1e-3
    def perim_cm(self):return self.perimeter * 0.1

    def Ix_at_point(self, dy_mm):
        """Parallel axis theorem: Ix about point offset dy from centroid."""
        return self.Ix + self.A * dy_mm**2

    def Iy_at_point(self, dx_mm):
        return self.Iy + self.A * dx_mm**2

    def bending_stress(self, Mx_kNm, y_mm):
        """Normal stress due to bending moment (MPa)."""
        if self.Ix < 1e-12:
            return 0.0
        return Mx_kNm * 1e6 / self.Ix * y_mm   # kNm→Nmm / mm⁴ * mm = MPa

    def axial_stress(self, N_kN):
        """Axial stress (MPa)."""
        if self.A < 1e-12:
            return 0.0
        return N_kN * 1000.0 / self.A

    def shear_stress_rect(self, Vy_kN, y_mm, h, w):
        """Parabolic shear stress for rectangular section (MPa)."""
        if self.Ix < 1e-12 or w < 1e-12:
            return 0.0
        Q = w * (h/2 - y_mm) * (h/2 + y_mm) / 2.0  # first moment
        tau = Vy_kN * 1000.0 * Q / (self.Ix * w)
        return tau


# ══════════════════════════════════════════════════════════════════════════════
# MATPLOTLIB CANVAS WIDGET
# ══════════════════════════════════════════════════════════════════════════════

class SectionCanvas(FigureCanvas):
    """Interactive matplotlib canvas for section visualization."""

    mouse_moved = pyqtSignal(float, float)  # world x, y in mm

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(8, 7), facecolor=CANVAS_BG)
        self.ax  = self.fig.add_axes([0.08, 0.08, 0.84, 0.84], facecolor=CANVAS_BG)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._style_axes()
        self.mpl_connect('motion_notify_event', self._on_mouse_move)

        # Current geometry / props
        self.geom         = None
        self.props        = None
        self.section_type = 'rect'
        self.params       = {}
        self.rotation     = 0.0
        self.mode         = 'elastic'
        self.loads        = {'N': 0.0, 'Mx': 0.0, 'Vy': 0.0}
        self.show_opts    = {
            'centroid': True, 'principal': True, 'shear': True,
            'ena': True, 'pna': False, 'dims': True, 'grid': True,
            'stress': True
        }
        self._probe_line  = None

    def _style_axes(self):
        ax = self.ax
        ax.set_aspect('equal')
        ax.tick_params(colors=DARK['text2'], labelsize=7)
        ax.set_xlabel('X (mm)', color=DARK['text2'], fontsize=8)
        ax.set_ylabel('Y (mm)', color=DARK['text2'], fontsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(DARK['border'])
        ax.grid(True, color='#ffffff', alpha=0.04, linewidth=0.5)
        ax.set_facecolor(CANVAS_BG)
        self.fig.patch.set_facecolor(CANVAS_BG)

    def _on_mouse_move(self, event):
        if event.inaxes == self.ax and event.xdata is not None:
            self.mouse_moved.emit(event.xdata, event.ydata)

    def update_plot(self, geom, props, section_type, params,
                    rotation, mode, loads, show_opts):
        self.geom         = geom
        self.props        = props
        self.section_type = section_type
        self.params       = params
        self.rotation     = rotation
        self.mode         = mode
        self.loads        = loads
        self.show_opts    = show_opts
        self._draw_all()

    def _draw_all(self):
        ax = self.ax
        ax.cla()
        self._style_axes()
        if show := self.show_opts.get('grid', True):
            ax.grid(True, color='#ffffff', alpha=0.04, linewidth=0.5)

        geom = self.geom
        if geom is None:
            self.draw()
            return

        p    = self.props
        rot  = math.radians(self.rotation)

        # ── Draw section ──────────────────────────────────────────────────────
        if self.mode == 'stress' and (self.loads['Mx'] != 0 or self.loads['N'] != 0):
            self._draw_stress_section(geom, p, rot)
        else:
            self._draw_plain_section(geom, rot)

        # ── Dimension callouts ───────────────────────────────────────────────
        if self.show_opts.get('dims'):
            self._draw_dimensions(geom, rot)

        # ── Elastic Neutral Axis ─────────────────────────────────────────────
        if self.show_opts.get('ena'):
            cx_w = p.Cx * math.cos(rot) - p.Cy * math.sin(rot)
            cy_w = p.Cx * math.sin(rot) + p.Cy * math.cos(rot)
            angle_na = -rot
            na_len = 600
            dx_na = na_len * math.cos(angle_na)
            dy_na = na_len * math.sin(angle_na)
            ax.plot([cx_w - dx_na, cx_w + dx_na],
                    [cy_w - dy_na, cy_w + dy_na],
                    color=ELASTIC_NA, linewidth=1.0, linestyle=(0,(6,4)),
                    alpha=0.7, label='Elastic NA', zorder=3)

        # ── Plastic Neutral Axis ─────────────────────────────────────────────
        if self.show_opts.get('pna') and p.Zpx > 0:
            pna_offset = p.pna_y - p.Cy
            cx_w = p.Cx * math.cos(rot) - p.Cy * math.sin(rot)
            cy_w = p.Cx * math.sin(rot) + p.Cy * math.cos(rot)
            pna_cx = cx_w - pna_offset * math.sin(rot)
            pna_cy = cy_w + pna_offset * math.cos(rot)
            angle_na = -rot
            na_len = 600
            dx_na = na_len * math.cos(angle_na)
            dy_na = na_len * math.sin(angle_na)
            ax.plot([pna_cx - dx_na, pna_cx + dx_na],
                    [pna_cy - dy_na, pna_cy + dy_na],
                    color=PLASTIC_NA, linewidth=1.5, linestyle=(0,(8,4)),
                    alpha=0.9, label='Plastic NA', zorder=3)
            ax.text(pna_cx + dx_na*0.9, pna_cy + dy_na*0.9, ' PNA',
                    color=PLASTIC_NA, fontsize=7, va='center')

        # ── Principal axes ───────────────────────────────────────────────────
        if self.show_opts.get('principal'):
            cx_w = p.Cx * math.cos(rot) - p.Cy * math.sin(rot)
            cy_w = p.Cx * math.sin(rot) + p.Cy * math.cos(rot)
            theta = math.radians(p.theta_p) + rot
            L = 500
            # Axis 1
            ax.annotate('', xy=(cx_w + L*math.cos(theta), cy_w + L*math.sin(theta)),
                        xytext=(cx_w - L*math.cos(theta), cy_w - L*math.sin(theta)),
                        arrowprops=dict(arrowstyle='->', color=PRINCIPAL1, lw=1.2))
            ax.text(cx_w + L*math.cos(theta)*1.02, cy_w + L*math.sin(theta)*1.02,
                    '1-1', color=PRINCIPAL1, fontsize=8, fontweight='bold')
            # Axis 2
            th2 = theta + math.pi/2
            ax.annotate('', xy=(cx_w + L*math.cos(th2), cy_w + L*math.sin(th2)),
                        xytext=(cx_w - L*math.cos(th2), cy_w - L*math.sin(th2)),
                        arrowprops=dict(arrowstyle='->', color=PRINCIPAL2, lw=1.2))
            ax.text(cx_w + L*math.cos(th2)*1.02, cy_w + L*math.sin(th2)*1.02,
                    '2-2', color=PRINCIPAL2, fontsize=8, fontweight='bold')

        # ── Centroid marker ──────────────────────────────────────────────────
        if self.show_opts.get('centroid'):
            cx_w = p.Cx * math.cos(rot) - p.Cy * math.sin(rot)
            cy_w = p.Cx * math.sin(rot) + p.Cy * math.cos(rot)
            ax.plot(cx_w, cy_w, 'o', color=CENTROID_CLR, markersize=8,
                    markeredgecolor='white', markeredgewidth=1.2, zorder=10)
            ax.plot([cx_w-20, cx_w+20], [cy_w, cy_w], '-', color=CENTROID_CLR, lw=0.8, alpha=0.7)
            ax.plot([cx_w, cx_w], [cy_w-20, cy_w+20], '-', color=CENTROID_CLR, lw=0.8, alpha=0.7)
            ax.text(cx_w+12, cy_w+12, 'C', color=CENTROID_CLR, fontsize=9, fontweight='bold')

        # ── Shear centre ─────────────────────────────────────────────────────
        if self.show_opts.get('shear'):
            scx_w = p.scx * math.cos(rot) - p.scy * math.sin(rot)
            scy_w = p.scx * math.sin(rot) + p.scy * math.cos(rot)
            ax.plot([scx_w-12, scx_w+12], [scy_w-12, scy_w+12], '-', color=SHEAR_CLR, lw=1.8, zorder=10)
            ax.plot([scx_w+12, scx_w-12], [scy_w-12, scy_w+12], '-', color=SHEAR_CLR, lw=1.8, zorder=10)
            circle_s = plt.Circle((scx_w, scy_w), 9, color=SHEAR_CLR, fill=False, lw=1.2, zorder=10)
            ax.add_patch(circle_s)
            ax.text(scx_w+13, scy_w+13, 'S', color=SHEAR_CLR, fontsize=9, fontweight='bold')

        # ── Plastic mode extra annotation ────────────────────────────────────
        if self.mode == 'plastic':
            self._annotate_plastic(p, rot)

        # ── Legend ───────────────────────────────────────────────────────────
        legend_handles = [
            Line2D([0],[0], marker='o', color='w', markerfacecolor=CENTROID_CLR, markersize=8, label='Centroid (C)'),
            Line2D([0],[0], marker='x', color=SHEAR_CLR, markersize=8, markeredgewidth=2, label='Shear Centre (S)'),
            Line2D([0],[0], color=PRINCIPAL1, linewidth=1.5, label='Principal 1-1'),
            Line2D([0],[0], color=PRINCIPAL2, linewidth=1.5, label='Principal 2-2'),
            Line2D([0],[0], color=ELASTIC_NA, linewidth=1, linestyle='--', label='Elastic NA'),
        ]
        if self.show_opts.get('pna'):
            legend_handles.append(
                Line2D([0],[0], color=PLASTIC_NA, linewidth=1.5, linestyle='--', label='Plastic NA')
            )
        leg = ax.legend(handles=legend_handles, loc='upper right',
                        fontsize=7, facecolor=DARK['panel'], edgecolor=DARK['border'],
                        labelcolor=DARK['text2'], framealpha=0.92)

        # ── Title ────────────────────────────────────────────────────────────
        mode_label = {'elastic':'Elastic','plastic':'Plastic','stress':'Stress','principal':'Principal'}
        ax.set_title(f'SectionLab  |  {mode_label.get(self.mode,"Elastic")} Analysis  |  θ = {self.rotation:.1f}°',
                     color=DARK['text'], fontsize=9, pad=6)

        self.fig.tight_layout(pad=0.5)
        self.draw()

    def _make_polygon_patch(self, pts, **kwargs):
        from matplotlib.patches import Polygon
        return Polygon(pts, **kwargs)

    def _draw_plain_section(self, geom, rot):
        ax = self.ax
        def rot_pts(pts):
            c, s = math.cos(rot), math.sin(rot)
            R = np.array([[c,-s],[s,c]])
            return pts @ R.T

        if isinstance(geom, np.ndarray):
            rpts = rot_pts(geom)
            patch = self._make_polygon_patch(rpts, closed=True,
                        facecolor=SECTION_CLR, alpha=SECTION_ALPHA,
                        edgecolor='#58a6ff', linewidth=1.5, zorder=2)
            ax.add_patch(patch)

        elif isinstance(geom, dict):
            gt = geom['type']
            if gt == 'hollow_rect':
                from matplotlib.patches import PathPatch
                from matplotlib.path import Path
                o = rot_pts(geom['outer'])
                i = rot_pts(geom['inner'])
                verts = list(o) + [o[0]] + list(i[::-1]) + [i[-1]]
                codes  = ([Path.MOVETO] + [Path.LINETO]*(len(o)-1) + [Path.CLOSEPOLY] +
                          [Path.MOVETO] + [Path.LINETO]*(len(i)-1) + [Path.CLOSEPOLY])
                path  = Path(verts, codes)
                patch = PathPatch(path, facecolor=SECTION_CLR, alpha=SECTION_ALPHA,
                                  edgecolor='#58a6ff', linewidth=1.5, zorder=2)
                ax.add_patch(patch)
            elif gt == 'circle':
                c = plt.Circle((0,0), geom['r'], facecolor=SECTION_CLR, alpha=SECTION_ALPHA,
                               edgecolor='#58a6ff', linewidth=1.5, zorder=2)
                ax.add_patch(c)
            elif gt == 'annulus':
                from matplotlib.patches import Annulus
                ann = plt.Circle((0,0), geom['ro'], facecolor=SECTION_CLR, alpha=SECTION_ALPHA,
                                 edgecolor='#58a6ff', linewidth=1.5, zorder=2)
                hole = plt.Circle((0,0), geom['ri'], facecolor=CANVAS_BG,
                                  edgecolor='#58a6ff', linewidth=1.5, zorder=3)
                ax.add_patch(ann)
                ax.add_patch(hole)

        # Auto-scale
        self._autoscale(geom)

    def _draw_stress_section(self, geom, p, rot):
        """Draw section with bending stress colour gradient."""
        ax = self.ax
        Mx = self.loads['Mx']
        N  = self.loads['N']

        # Draw base section
        self._draw_plain_section(geom, rot)

        # Overlay stress gradient using horizontal strips
        h = self.params.get('h', self.params.get('r_o',100)*2)
        w = self.params.get('w', self.params.get('b_f', self.params.get('r_o',100)*2))
        n_strips = 60
        ys = np.linspace(-h/2, h/2, n_strips+1)

        sigma_axial = p.axial_stress(N)

        for i in range(n_strips):
            y_mid = (ys[i] + ys[i+1]) / 2.0
            y_from_cent = y_mid - p.Cy
            sigma = sigma_axial + p.bending_stress(Mx, y_from_cent)

            if sigma > 0.1:
                colour = TENSION_CLR
            elif sigma < -0.1:
                colour = COMPRESS_CLR
            else:
                colour = '#ffffff'

            intensity = min(abs(sigma) / (max(abs(p.bending_stress(Mx, p.ymax or h/2)), 1e-3)), 1.0)
            intensity = max(intensity, 0.05)

            alpha_strip = intensity * 0.6

            # Draw strip for rect-like sections
            strip_pts = np.array([
                [-w/2, ys[i]], [w/2, ys[i]], [w/2, ys[i+1]], [-w/2, ys[i+1]]
            ])
            c_, s_ = math.cos(rot), math.sin(rot)
            R_ = np.array([[c_,-s_],[s_,c_]])
            strip_rot = strip_pts @ R_.T
            patch = self._make_polygon_patch(strip_rot, closed=True,
                        facecolor=colour, alpha=alpha_strip,
                        edgecolor='none', zorder=4)
            ax.add_patch(patch)

        # NA line
        sigma_top = sigma_axial + p.bending_stress(Mx, p.ymax)
        sigma_bot = sigma_axial + p.bending_stress(Mx, p.ymin)
        if abs(sigma_top - sigma_bot) > 1e-6:
            y_na_local = -sigma_axial * p.Ix / (Mx * 1e6) + p.Cy if Mx != 0 else p.Cy
        else:
            y_na_local = p.Cy

        # Stress diagram on right side
        self._draw_stress_diagram(p, Mx, N, h, w)

    def _draw_stress_diagram(self, p, Mx, N, h, w):
        ax = self.ax
        n_pts = 50
        ys_mm = np.linspace(-h/2, h/2, n_pts)
        sigma_vals = []
        for y in ys_mm:
            y_from_c = y - p.Cy
            s = p.axial_stress(N) + p.bending_stress(Mx, y_from_c)
            sigma_vals.append(s)

        sigma_vals = np.array(sigma_vals)
        sig_max = max(abs(sigma_vals)) if len(sigma_vals) else 1.0
        if sig_max < 1e-6:
            return

        # Scale to plot space
        scale = w * 0.5 / sig_max
        x_diag = w/2 + 30 + sigma_vals * scale
        colours = [TENSION_CLR if s >= 0 else COMPRESS_CLR for s in sigma_vals]

        ax.fill_betweenx(ys_mm, w/2 + 30, x_diag,
                          where=sigma_vals >= 0, color=TENSION_CLR, alpha=0.3)
        ax.fill_betweenx(ys_mm, w/2 + 30, x_diag,
                          where=sigma_vals <= 0, color=COMPRESS_CLR, alpha=0.3)
        ax.plot(x_diag, ys_mm, color='#e6edf3', linewidth=1.0)
        ax.axvline(x=w/2+30, color=DARK['text3'], linewidth=0.5, linestyle='--')

        ax.text(w/2 + 30, h/2 + 20, f'σ_max={sigma_vals[-1]:.1f}',
                color=COMPRESS_CLR if sigma_vals[-1] < 0 else TENSION_CLR,
                fontsize=7)
        ax.text(w/2 + 30, -h/2 - 20, f'σ_min={sigma_vals[0]:.1f}',
                color=COMPRESS_CLR if sigma_vals[0] < 0 else TENSION_CLR,
                fontsize=7)

    def _annotate_plastic(self, p, rot):
        ax = self.ax
        cx_w = p.Cx * math.cos(rot) - p.Cy * math.sin(rot)
        cy_w = p.Cx * math.sin(rot) + p.Cy * math.cos(rot)
        sfx_text = f'Sfx = {p.sfx:.3f}'
        ax.text(0.02, 0.97, sfx_text, transform=ax.transAxes,
                color=PLASTIC_NA, fontsize=8, va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=DARK['panel'],
                          edgecolor=DARK['border'], alpha=0.85))

    def _draw_dimensions(self, geom, rot):
        ax = self.ax
        p  = self.params
        h  = p.get('h', p.get('r_o',100)*2)
        w  = p.get('w', p.get('b_f', p.get('r_o',100)*2))

        clr = DARK['text3']
        lw  = 0.6
        # Width
        y_off = -h/2 - 25
        ax.annotate('', xy=(w/2, y_off), xytext=(-w/2, y_off),
                    arrowprops=dict(arrowstyle='<->', color=clr, lw=lw))
        ax.text(0, y_off - 12, f'{w:.0f} mm', color=clr, fontsize=7, ha='center')

        # Height
        x_off = w/2 + 25
        ax.annotate('', xy=(x_off, h/2), xytext=(x_off, -h/2),
                    arrowprops=dict(arrowstyle='<->', color=clr, lw=lw))
        ax.text(x_off + 10, 0, f'{h:.0f} mm', color=clr, fontsize=7,
                ha='left', va='center', rotation=90)

    def _autoscale(self, geom):
        ax = self.ax
        p = self.params
        h = p.get('h', p.get('r_o',100)*2)
        w = p.get('w', p.get('b_f', p.get('r_o',100)*2))
        pad = max(h, w) * 0.55
        ax.set_xlim(-w/2 - pad, w/2 + pad + (w*0.6 if self.mode=='stress' else 0))
        ax.set_ylim(-h/2 - pad, h/2 + pad)

    def probe_point(self, wx, wy, props):
        """Draw probe crosshair and live MOI readout."""
        ax = self.ax
        if self._probe_line:
            for l in self._probe_line:
                try: l.remove()
                except: pass
        l1, = ax.plot(wx, wy, '+', color='#e3b341', markersize=14,
                      markeredgewidth=1.5, zorder=20)

        rot = math.radians(self.rotation)
        cpx = props.Cx * math.cos(rot) - props.Cy * math.sin(rot)
        cpy = props.Cx * math.sin(rot) + props.Cy * math.cos(rot)
        l2, = ax.plot([cpx, wx], [cpy, wy], '--', color='#e3b341',
                      linewidth=0.8, alpha=0.5, zorder=19)
        self._probe_line = [l1, l2]
        self.draw()


# ══════════════════════════════════════════════════════════════════════════════
# STYLED WIDGETS
# ══════════════════════════════════════════════════════════════════════════════

QSTYLE = f"""
QMainWindow, QWidget {{
    background-color: {DARK['bg']};
    color: {DARK['text']};
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 11px;
}}
QGroupBox {{
    border: 1px solid {DARK['border']};
    border-radius: 5px;
    margin-top: 8px;
    padding-top: 6px;
    color: {DARK['text2']};
    font-size: 10px;
    font-weight: bold;
    text-transform: uppercase;
    letter-spacing: 1px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 4px;
    color: {DARK['text3']};
    font-size: 9px;
}}
QLabel {{ color: {DARK['text2']}; font-size: 10px; }}
QLabel#val {{ color: {DARK['text']}; font-family: monospace; font-size: 11px; }}
QLabel#val_accent {{ color: {DARK['accent']}; font-family: monospace; font-size: 11px; font-weight: bold; }}
QLabel#val_green  {{ color: {DARK['green']}; font-family: monospace; font-size: 11px; }}
QLabel#val_orange {{ color: {DARK['orange']}; font-family: monospace; font-size: 11px; }}
QLabel#val_purple {{ color: {DARK['purple']}; font-family: monospace; font-size: 11px; }}
QLabel#val_red    {{ color: {DARK['red']}; font-family: monospace; font-size: 11px; }}
QLabel#val_teal   {{ color: {DARK['teal']}; font-family: monospace; font-size: 11px; }}

QDoubleSpinBox, QSpinBox {{
    background: {DARK['panel2']};
    border: 1px solid {DARK['border']};
    border-radius: 4px;
    padding: 2px 5px;
    color: {DARK['text']};
    font-family: monospace;
    font-size: 11px;
    min-width: 70px;
}}
QDoubleSpinBox:focus, QSpinBox:focus {{
    border-color: {DARK['accent']};
}}
QSlider::groove:horizontal {{
    height: 3px;
    background: {DARK['border']};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {DARK['accent']};
    width: 13px; height: 13px;
    border-radius: 7px;
    margin: -5px 0;
}}
QSlider::sub-page:horizontal {{
    background: {DARK['accent2']};
    border-radius: 2px;
}}
QPushButton {{
    background: {DARK['panel2']};
    border: 1px solid {DARK['border']};
    border-radius: 5px;
    padding: 5px 12px;
    color: {DARK['text2']};
}}
QPushButton:hover {{ background: {DARK['border']}; color: {DARK['text']}; }}
QPushButton:checked {{ background: {DARK['accent2']}; border-color: {DARK['accent']}; color: white; }}
QPushButton:pressed {{ background: {DARK['accent2']}; }}
QComboBox {{
    background: {DARK['panel2']};
    border: 1px solid {DARK['border']};
    border-radius: 4px;
    padding: 3px 6px;
    color: {DARK['text']};
}}
QComboBox::drop-down {{ border: none; }}
QComboBox QAbstractItemView {{
    background: {DARK['panel']};
    border: 1px solid {DARK['border']};
    selection-background-color: {DARK['accent2']};
    color: {DARK['text']};
}}
QScrollArea, QScrollBar {{
    background: {DARK['panel']};
    border: none;
}}
QScrollBar:vertical {{
    width: 6px; background: transparent;
}}
QScrollBar::handle:vertical {{
    background: {DARK['border']}; border-radius: 3px;
}}
QTabWidget::pane {{
    border: 1px solid {DARK['border']};
    background: {DARK['panel']};
}}
QTabBar::tab {{
    background: {DARK['panel2']};
    color: {DARK['text2']};
    padding: 6px 14px;
    border: 1px solid {DARK['border']};
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    font-size: 11px;
}}
QTabBar::tab:selected {{
    background: {DARK['accent2']};
    color: white;
}}
QTabBar::tab:hover {{
    background: {DARK['border']};
    color: {DARK['text']};
}}
QStatusBar {{
    background: {DARK['panel']};
    color: {DARK['text3']};
    font-size: 10px;
    border-top: 1px solid {DARK['border']};
}}
QCheckBox {{
    color: {DARK['text2']};
    font-size: 10px;
    spacing: 6px;
}}
QCheckBox::indicator {{
    width: 14px; height: 14px;
    border: 1px solid {DARK['border']};
    border-radius: 3px;
    background: {DARK['panel2']};
}}
QCheckBox::indicator:checked {{
    background: {DARK['accent2']};
    border-color: {DARK['accent']};
}}
QFrame[frameShape="4"], QFrame[frameShape="5"] {{
    color: {DARK['border']};
}}
"""


def make_val_label(text='—', style='val'):
    lbl = QLabel(text)
    lbl.setObjectName(style)
    lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
    return lbl


def make_prop_row(name, style='val'):
    name_lbl = QLabel(name)
    val_lbl  = make_val_label('—', style)
    return name_lbl, val_lbl


# ══════════════════════════════════════════════════════════════════════════════
# LEFT PANEL — INPUTS
# ══════════════════════════════════════════════════════════════════════════════

SECTION_TYPES = [
    ('rect',        'Rectangle'),
    ('hollow_rect', 'Hollow Rectangle'),
    ('circle',      'Circle'),
    ('hollow_circle','Hollow Circle'),
    ('isection',    'I-Section'),
    ('tsection',    'T-Section'),
    ('csection',    'C-Section (Channel)'),
    ('angle',       'Angle Section'),
]

SECTION_PARAMS = {
    'rect':         [('w','Width',10,800,1),('h','Height',10,800,1)],
    'hollow_rect':  [('w','Width',30,800,1),('h','Height',30,800,1),('t','Wall Thick',2,100,0.5)],
    'circle':       [('r_o','Radius',5,400,1)],
    'hollow_circle':[('r_o','Outer Radius',10,400,1),('r_i','Inner Radius',5,390,1)],
    'isection':     [('h','Depth',50,800,1),('b_f','Flange Width',30,500,1),
                     ('t_f','Flange Thick',4,60,0.5),('t_w','Web Thick',3,40,0.5)],
    'tsection':     [('h','Depth',50,800,1),('b_f','Flange Width',30,500,1),
                     ('t_f','Flange Thick',4,60,0.5),('t_w','Web Thick',3,40,0.5)],
    'csection':     [('h','Depth',50,600,1),('b_f','Flange Width',30,400,1),
                     ('t_f','Flange Thick',4,50,0.5),('t_w','Web Thick',3,30,0.5)],
    'angle':        [('l1','Leg 1',20,400,1),('l2','Leg 2',20,400,1),('t','Thickness',2,50,0.5)],
}

DEFAULT_PARAMS = {
    'rect':         {'w':200,'h':300},
    'hollow_rect':  {'w':200,'h':300,'t':12},
    'circle':       {'r_o':100},
    'hollow_circle':{'r_o':100,'r_i':70},
    'isection':     {'h':300,'b_f':150,'t_f':14,'t_w':8},
    'tsection':     {'h':200,'b_f':150,'t_f':14,'t_w':8},
    'csection':     {'h':200,'b_f':100,'t_f':12,'t_w':8},
    'angle':        {'l1':100,'l2':80,'t':10},
}


class ParamWidget(QWidget):
    """A labelled spinbox + slider pair for one parameter."""

    changed = pyqtSignal()

    def __init__(self, key, label, mn, mx, step, parent=None):
        super().__init__(parent)
        self.key = key
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0,0,0,2)
        lay.setSpacing(2)

        row = QHBoxLayout()
        self.lbl = QLabel(f'{label}')
        self.lbl.setMinimumWidth(100)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(mn, mx)
        self.spin.setSingleStep(step)
        self.spin.setDecimals(1 if step < 1 else 0)
        self.spin.setSuffix(' mm')
        row.addWidget(self.lbl)
        row.addWidget(self.spin)
        lay.addLayout(row)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(int(mn*10), int(mx*10))
        self.slider.setTickInterval(int((mx-mn)*10//10))
        lay.addWidget(self.slider)

        # Sync
        self.spin.valueChanged.connect(self._spin_changed)
        self.slider.valueChanged.connect(self._slider_changed)
        self._blocking = False

    def setValue(self, v):
        self._blocking = True
        self.spin.setValue(v)
        self.slider.setValue(int(v*10))
        self._blocking = False

    def value(self):
        return self.spin.value()

    def _spin_changed(self, v):
        if not self._blocking:
            self._blocking = True
            self.slider.setValue(int(v*10))
            self._blocking = False
            self.changed.emit()

    def _slider_changed(self, v):
        if not self._blocking:
            self._blocking = True
            self.spin.setValue(v/10.0)
            self._blocking = False
            self.changed.emit()


class InputPanel(QWidget):
    params_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(290)
        self._param_widgets = {}
        self._section_type = 'rect'

        main_lay = QVBoxLayout(self)
        main_lay.setContentsMargins(8,8,8,8)
        main_lay.setSpacing(6)

        # ── Section library ──────────────────────────────────────────────────
        sec_grp = QGroupBox('Section Library')
        sec_lay = QGridLayout(sec_grp)
        sec_lay.setSpacing(4)
        self._sec_btns = {}
        for i, (key, label) in enumerate(SECTION_TYPES):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setFixedHeight(26)
            btn.clicked.connect(lambda chk, k=key: self._set_section(k))
            self._sec_btns[key] = btn
            sec_lay.addWidget(btn, i//2, i%2)
        main_lay.addWidget(sec_grp)

        # ── Geometry controls ─────────────────────────────────────────────────
        self._geom_grp = QGroupBox('Geometry')
        self._geom_lay = QVBoxLayout(self._geom_grp)
        self._geom_lay.setSpacing(4)
        main_lay.addWidget(self._geom_grp)

        # ── Rotation ─────────────────────────────────────────────────────────
        rot_grp = QGroupBox('Orientation')
        rot_lay = QVBoxLayout(rot_grp)
        rot_row = QHBoxLayout()
        rot_row.addWidget(QLabel('Rotation'))
        self._rot_spin = QDoubleSpinBox()
        self._rot_spin.setRange(-180, 180)
        self._rot_spin.setSingleStep(1)
        self._rot_spin.setDecimals(1)
        self._rot_spin.setSuffix(' °')
        rot_row.addWidget(self._rot_spin)
        rot_lay.addLayout(rot_row)
        self._rot_slider = QSlider(Qt.Orientation.Horizontal)
        self._rot_slider.setRange(-1800, 1800)
        rot_lay.addWidget(self._rot_slider)
        self._rot_spin.valueChanged.connect(self._rot_spin_ch)
        self._rot_slider.valueChanged.connect(self._rot_slider_ch)
        self._rot_blocking = False
        main_lay.addWidget(rot_grp)

        # ── Loads ─────────────────────────────────────────────────────────────
        load_grp = QGroupBox('Applied Loads')
        load_lay = QGridLayout(load_grp)
        load_lay.setSpacing(4)
        self._load_spins = {}
        for row_i, (key, label, suffix) in enumerate([
            ('N','Axial N','kN'), ('Mx','Moment Mx','kNm'), ('Vy','Shear Vy','kN')
        ]):
            load_lay.addWidget(QLabel(label), row_i, 0)
            sp = QDoubleSpinBox()
            sp.setRange(-99999, 99999)
            sp.setSingleStep(10)
            sp.setDecimals(1)
            sp.setSuffix(f' {suffix}')
            sp.valueChanged.connect(self.params_changed)
            load_lay.addWidget(sp, row_i, 1)
            self._load_spins[key] = sp
        main_lay.addWidget(load_grp)

        # ── Display toggles ───────────────────────────────────────────────────
        disp_grp = QGroupBox('Display')
        disp_lay = QVBoxLayout(disp_grp)
        disp_lay.setSpacing(2)
        self._checks = {}
        for key, label, default in [
            ('centroid', 'Show Centroid', True),
            ('principal','Show Principal Axes', True),
            ('shear',    'Show Shear Centre', True),
            ('ena',      'Show Elastic NA', True),
            ('pna',      'Show Plastic NA', False),
            ('dims',     'Dimension Callouts', True),
            ('grid',     'Grid', True),
        ]:
            cb = QCheckBox(label)
            cb.setChecked(default)
            cb.stateChanged.connect(self.params_changed)
            disp_lay.addWidget(cb)
            self._checks[key] = cb
        main_lay.addWidget(disp_grp)

        main_lay.addStretch()
        self._set_section('rect')

    def _set_section(self, key):
        self._section_type = key
        for k, btn in self._sec_btns.items():
            btn.setChecked(k == key)

        # Clear old param widgets
        for pw in self._param_widgets.values():
            pw.setParent(None)
        self._param_widgets.clear()

        # Build new ones
        defs = DEFAULT_PARAMS.get(key, {})
        for pkey, label, mn, mx, step in SECTION_PARAMS.get(key, []):
            pw = ParamWidget(pkey, label, mn, mx, step)
            pw.setValue(defs.get(pkey, (mn+mx)/2))
            pw.changed.connect(self.params_changed)
            self._geom_lay.addWidget(pw)
            self._param_widgets[pkey] = pw

        self.params_changed.emit()

    def _rot_spin_ch(self, v):
        if not self._rot_blocking:
            self._rot_blocking = True
            self._rot_slider.setValue(int(v*10))
            self._rot_blocking = False
            self.params_changed.emit()

    def _rot_slider_ch(self, v):
        if not self._rot_blocking:
            self._rot_blocking = True
            self._rot_spin.setValue(v/10.0)
            self._rot_blocking = False
            self.params_changed.emit()

    # ── Getters ───────────────────────────────────────────────────────────────
    def get_section_type(self): return self._section_type

    def get_params(self):
        d = {}
        for k, pw in self._param_widgets.items():
            d[k] = pw.value()
        return d

    def get_rotation(self): return self._rot_spin.value()

    def get_loads(self):
        return {k: sp.value() for k, sp in self._load_spins.items()}

    def get_show_opts(self):
        return {k: cb.isChecked() for k, cb in self._checks.items()}


# ══════════════════════════════════════════════════════════════════════════════
# RIGHT PANEL — RESULTS
# ══════════════════════════════════════════════════════════════════════════════

class ResultsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(260)
        self._labels = {}

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(8,8,8,8)
        lay.setSpacing(6)

        def add_group(title, rows):
            grp = QGroupBox(title)
            gl  = QGridLayout(grp)
            gl.setSpacing(3)
            for i, (name, key, style) in enumerate(rows):
                lbl = QLabel(name)
                val = make_val_label('—', style)
                gl.addWidget(lbl, i, 0)
                gl.addWidget(val, i, 1)
                self._labels[key] = val
            lay.addWidget(grp)

        add_group('Elastic Properties', [
            ('Area A (cm²)',       'A',     'val_accent'),
            ('Perimeter (cm)',     'perim', 'val'),
            ('Centroid ȳ (mm)',    'Cy',    'val'),
            ('Centroid x̄ (mm)',   'Cx',    'val'),
            ('Ix (cm⁴)',           'Ix',    'val_accent'),
            ('Iy (cm⁴)',           'Iy',    'val_accent'),
            ('Ixy (cm⁴)',          'Ixy',   'val'),
            ('rx (cm)',            'rx',    'val_green'),
            ('ry (cm)',            'ry',    'val_green'),
            ('Zx (cm³)',           'Zx',    'val'),
            ('Zy (cm³)',           'Zy',    'val'),
        ])

        add_group('Principal Properties', [
            ('I₁ (cm⁴)',           'I1',     'val_purple'),
            ('I₂ (cm⁴)',           'I2',     'val_purple'),
            ('θ_p (°)',            'theta_p','val'),
            ('I₁/I₂ ratio',       'ratio',  'val'),
        ])

        add_group('Plastic Properties', [
            ('Zpx (cm³)',          'Zpx',   'val_orange'),
            ('Zpy (cm³)',          'Zpy',   'val_orange'),
            ('Shape Factor Sfx',  'sfx',   'val_orange'),
            ('Shape Factor Sfy',  'sfy',   'val_orange'),
            ('PNA y (mm)',         'pna_y', 'val'),
        ])

        add_group('Stress Analysis', [
            ('σ_axial (MPa)',      'saxial', 'val'),
            ('σ_max (MPa)',        'smax',   'val_red'),
            ('σ_min (MPa)',        'smin',   'val_accent'),
            ('τ_max est. (MPa)',   'tmax',   'val_orange'),
        ])

        add_group('Global (Rotated)', [
            ('Ix_global (cm⁴)',   'Ixg',   'val_teal'),
            ('Iy_global (cm⁴)',   'Iyg',   'val_teal'),
            ('Ixy_global (cm⁴)',  'Ixyg',  'val'),
        ])

        add_group('Probe (Cursor)', [
            ('X (mm)',            'probe_x',  'val'),
            ('Y (mm)',            'probe_y',  'val'),
            ('dx from C (mm)',    'probe_dx', 'val_accent'),
            ('dy from C (mm)',    'probe_dy', 'val_accent'),
            ('r from C (mm)',     'probe_r',  'val'),
            ('Ix @ point (cm⁴)', 'probe_Ix', 'val_accent'),
            ('Iy @ point (cm⁴)', 'probe_Iy', 'val_accent'),
        ])

        lay.addStretch()
        scroll.setWidget(inner)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0,0,0,0)
        outer.addWidget(scroll)

    def update(self, p: SectionProperties, loads: dict, mode: str):
        def s(v, dp=2, unit=''):
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return '—'
            return f'{v:.{dp}f}{unit}'

        self._set('A',      s(p.A_cm2(), 2))
        self._set('perim',  s(p.perim_cm(), 2))
        self._set('Cy',     s(p.Cy, 2))
        self._set('Cx',     s(p.Cx, 2))
        self._set('Ix',     s(p.Ix_cm4(), 2))
        self._set('Iy',     s(p.Iy_cm4(), 2))
        self._set('Ixy',    s(p.Ixy_cm4(), 3))
        self._set('rx',     s(p.rx_cm(), 3))
        self._set('ry',     s(p.ry_cm(), 3))
        self._set('Zx',     s(p.Zx_cm3(), 2))
        self._set('Zy',     s(p.Zy_cm3(), 2))
        self._set('I1',     s(p.I1_cm4(), 2))
        self._set('I2',     s(p.I2_cm4(), 2))
        self._set('theta_p',s(p.theta_p, 2, '°'))
        ratio = p.I1/p.I2 if abs(p.I2) > 1e-10 else float('inf')
        self._set('ratio',  s(ratio, 3) if not math.isinf(ratio) else '∞')
        self._set('Zpx',    s(p.Zpx_cm3(), 2))
        self._set('Zpy',    s(p.Zpy_cm3(), 2))
        self._set('sfx',    s(p.sfx, 4))
        self._set('sfy',    s(p.sfy, 4))
        self._set('pna_y',  s(p.pna_y, 2))
        self._set('Ixg',    s(p.Ixg_cm4(), 2))
        self._set('Iyg',    s(p.Iyg_cm4(), 2))
        self._set('Ixyg',   s(p.Ixyg * 1e-4, 3))

        # Stress
        N  = loads.get('N', 0)
        Mx = loads.get('Mx', 0)
        Vy = loads.get('Vy', 0)
        sigma_a = p.axial_stress(N)
        sigma_b_max = p.bending_stress(Mx, p.ymax) if p.Ix > 0 else 0
        sigma_b_min = p.bending_stress(Mx, p.ymin) if p.Ix > 0 else 0
        smax = sigma_a + sigma_b_max
        smin = sigma_a + sigma_b_min
        tau_max = 1.5 * Vy * 1000 / p.A if p.A > 0 else 0
        self._set('saxial', s(sigma_a, 2))
        self._set('smax',   s(smax, 2))
        self._set('smin',   s(smin, 2))
        self._set('tmax',   s(tau_max, 2))

    def update_probe(self, wx, wy, p: SectionProperties, rotation_deg):
        rot = math.radians(rotation_deg)
        cpx = p.Cx * math.cos(rot) - p.Cy * math.sin(rot)
        cpy = p.Cx * math.sin(rot) + p.Cy * math.cos(rot)
        dx = wx - cpx; dy = wy - cpy
        r  = math.hypot(dx, dy)
        Ix_pt = p.Ix_at_point(dy)
        Iy_pt = p.Iy_at_point(dx)

        self._set('probe_x',  f'{wx:.2f}')
        self._set('probe_y',  f'{wy:.2f}')
        self._set('probe_dx', f'{dx:.2f}')
        self._set('probe_dy', f'{dy:.2f}')
        self._set('probe_r',  f'{r:.2f}')
        self._set('probe_Ix', f'{Ix_pt*1e-4:.2f}')
        self._set('probe_Iy', f'{Iy_pt*1e-4:.2f}')

    def _set(self, key, text):
        if key in self._labels:
            self._labels[key].setText(text)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN WINDOW
# ══════════════════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('SectionLab v1.0 — Professional Section Analysis')
        self.resize(1400, 860)
        self.setMinimumSize(1100, 700)

        self._props    = SectionProperties()
        self._geom     = None
        self._mode     = 'elastic'

        self._build_ui()
        self._apply_style()
        self._connect_signals()
        self._on_params_changed()   # Initial render

    def _build_ui(self):
        # ── Central widget ────────────────────────────────────────────────────
        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QHBoxLayout(central)
        main_lay.setContentsMargins(0,0,0,0)
        main_lay.setSpacing(0)

        # Left panel
        self._input_panel = InputPanel()
        left_frame = QFrame()
        left_frame.setFrameShape(QFrame.Shape.NoFrame)
        left_frame.setStyleSheet(f'background:{DARK["panel"]}; border-right:1px solid {DARK["border"]};')
        lf_lay = QVBoxLayout(left_frame)
        lf_lay.setContentsMargins(0,0,0,0)

        # Mode tabs at top of left
        mode_tabs = QTabWidget()
        mode_tabs.setTabPosition(QTabWidget.TabPosition.North)
        mode_tabs.setFixedHeight(36)
        for label in ['Elastic','Plastic','Stress','Principal']:
            mode_tabs.addTab(QWidget(), label)
        mode_tabs.currentChanged.connect(self._on_mode_changed)
        lf_lay.addWidget(mode_tabs)

        scroll_left = QScrollArea()
        scroll_left.setWidgetResizable(True)
        scroll_left.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_left.setWidget(self._input_panel)
        lf_lay.addWidget(scroll_left)
        main_lay.addWidget(left_frame)

        # Centre canvas
        self._canvas = SectionCanvas()
        main_lay.addWidget(self._canvas, stretch=1)

        # Right panel
        self._results = ResultsPanel()
        right_frame = QFrame()
        right_frame.setFrameShape(QFrame.Shape.NoFrame)
        right_frame.setStyleSheet(f'background:{DARK["panel"]}; border-left:1px solid {DARK["border"]};')
        rf_lay = QVBoxLayout(right_frame)
        rf_lay.setContentsMargins(0,0,0,0)
        rf_header = QLabel('  📊  Results')
        rf_header.setStyleSheet(f'''
            background:{DARK["panel2"]}; color:{DARK["accent"]};
            font-weight:bold; font-size:12px; padding:8px;
            border-bottom:1px solid {DARK["border"]};
        ''')
        rf_lay.addWidget(rf_header)
        rf_lay.addWidget(self._results)
        main_lay.addWidget(right_frame)

        # ── Status bar ────────────────────────────────────────────────────────
        self._status = self.statusBar()
        self._lbl_mode    = QLabel('  Mode: Elastic')
        self._lbl_section = QLabel('  Section: Rectangle')
        self._lbl_cursor  = QLabel('  Cursor: —')
        self._lbl_area    = QLabel('  A: —')
        self._lbl_ix      = QLabel('  Ix: —')
        self._status.addWidget(self._lbl_mode)
        self._status.addWidget(self._sep())
        self._status.addWidget(self._lbl_section)
        self._status.addWidget(self._sep())
        self._status.addWidget(self._lbl_cursor)
        self._status.addWidget(self._sep())
        self._status.addWidget(self._lbl_area)
        self._status.addWidget(self._sep())
        self._status.addWidget(self._lbl_ix)
        self._status.addPermanentWidget(QLabel('SectionLab v1.0  '))

    def _sep(self):
        f = QFrame()
        f.setFrameShape(QFrame.Shape.VLine)
        f.setStyleSheet(f'color:{DARK["border"]};')
        return f

    def _apply_style(self):
        self.setStyleSheet(QSTYLE)

    def _connect_signals(self):
        self._input_panel.params_changed.connect(self._on_params_changed)
        self._canvas.mouse_moved.connect(self._on_mouse_moved)

    def _on_mode_changed(self, idx):
        modes = ['elastic','plastic','stress','principal']
        self._mode = modes[idx]
        self._lbl_mode.setText(f'  Mode: {modes[idx].title()}')
        self._on_params_changed()

    def _on_params_changed(self):
        stype   = self._input_panel.get_section_type()
        params  = self._input_panel.get_params()
        rot     = self._input_panel.get_rotation()
        loads   = self._input_panel.get_loads()
        show    = self._input_panel.get_show_opts()

        # Build geometry
        geom = self._build_geom(stype, params)
        self._geom = geom

        # Compute properties
        try:
            self._props.compute(geom, stype, params, rotation_deg=rot)
        except Exception as e:
            print(f'Compute error: {e}')
            return

        # Update canvas
        self._canvas.update_plot(geom, self._props, stype, params, rot,
                                  self._mode, loads, show)

        # Update results
        self._results.update(self._props, loads, self._mode)

        # Status bar
        p = self._props
        name_map = dict(SECTION_TYPES)
        self._lbl_section.setText(f'  Section: {name_map.get(stype, stype)}')
        self._lbl_area.setText(f'  A = {p.A_cm2():.2f} cm²')
        self._lbl_ix.setText(f'  Ix = {p.Ix_cm4():.1f} cm⁴')

    def _on_mouse_moved(self, wx, wy):
        p = self._props
        if p is None:
            return
        rot = self._input_panel.get_rotation()
        self._results.update_probe(wx, wy, p, rot)
        self._canvas.probe_point(wx, wy, p)
        self._lbl_cursor.setText(f'  Cursor: ({wx:.1f}, {wy:.1f}) mm')

    @staticmethod
    def _build_geom(stype, params):
        p = params
        if stype == 'rect':
            return SectionGeometry.rectangle(p.get('w',200), p.get('h',300))
        elif stype == 'hollow_rect':
            return SectionGeometry.hollow_rectangle(p.get('w',200), p.get('h',300), p.get('t',12))
        elif stype == 'circle':
            return SectionGeometry.circle(p.get('r_o',100))
        elif stype == 'hollow_circle':
            return SectionGeometry.hollow_circle(p.get('r_o',100), p.get('r_i',70))
        elif stype == 'isection':
            return SectionGeometry.i_section(p.get('h',300), p.get('b_f',150),
                                              p.get('t_f',14), p.get('t_w',8))
        elif stype == 'tsection':
            return SectionGeometry.t_section(p.get('h',200), p.get('b_f',150),
                                              p.get('t_f',14), p.get('t_w',8))
        elif stype == 'csection':
            return SectionGeometry.c_section(p.get('h',200), p.get('b_f',100),
                                              p.get('t_f',12), p.get('t_w',8))
        elif stype == 'angle':
            return SectionGeometry.angle(p.get('l1',100), p.get('l2',80), p.get('t',10))
        return SectionGeometry.rectangle(200, 300)


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    app = QApplication(sys.argv)
    app.setApplicationName('SectionLab')
    app.setApplicationVersion('1.0')

    # High-DPI
    app.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
