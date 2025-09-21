# container_packer.py
# 极简版：单函数 pack_one_box()
# - 每次调用传入 (l, w, h)，在容器中规划并放置，更新交互式3D HTML
# - 默认容器尺寸 90x60x60（可在第一次或 reset=True 时设置）
# - 约束：最薄边竖直（“平的不要竖起来”）
# - 依赖：plotly

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Iterable, Dict
import itertools, os

import plotly.graph_objects as go

# -------------------- 内部数据结构 --------------------
@dataclass
class Placement:
    box_id: str
    x: int; y: int; z: int
    dx: int; dy: int; dz: int

def _aabb_overlap(a, b) -> bool:
    ax, ay, az, adx, ady, adz = a
    bx, by, bz, bdx, bdy, bdz = b
    return not (ax+adx <= bx or bx+bdx <= ax or
                ay+ady <= by or by+bdy <= ay or
                az+adz <= bz or bz+bdz <= az)

class _ExtremePointPacker:
    """
    原点在容器左-后-下角 (0,0,0)，X/Y/Z 分别为 长/宽/高 方向。
    每次放置后，在 x+/y+/z+ 方向生成新极点。
    """
    def __init__(self, L:int, W:int, H:int):
        self.L, self.W, self.H = int(L), int(W), int(H)
        self.placements: List[Placement] = []
        self.extreme_points: List[Tuple[int,int,int]] = [(0,0,0)]

    def _point_inside_any_box(self, p:Tuple[int,int,int]) -> bool:
        px, py, pz = p
        for pl in self.placements:
            if (pl.x <= px < pl.x+pl.dx and
                pl.y <= py < pl.y+pl.dy and
                pl.z <= pz < pl.z+pl.dz):
                return True
        return False

    def _clean_extreme_points(self):
        uniq, seen = [], set()
        for p in self.extreme_points:
            if p in seen: 
                continue
            seen.add(p)
            x,y,z = p
            if not (0 <= x <= self.L and 0 <= y <= self.W and 0 <= z <= self.H):
                continue
            if self._point_inside_any_box(p):
                continue
            uniq.append(p)
        # 低/后/左优先
        uniq.sort(key=lambda t: (t[2], t[1], t[0]))
        self.extreme_points = uniq

    def _add_extreme_points_from(self, x:int,y:int,z:int, dx:int,dy:int,dz:int):
        self.extreme_points.extend([
            (x+dx, y,    z),
            (x,    y+dy, z),
            (x,    y,    z+dz),
        ])
        self._clean_extreme_points()

    def _fits(self, x:int,y:int,z:int, dx:int,dy:int,dz:int) -> bool:
        if x+dx > self.L or y+dy > self.W or z+dz > self.H:
            return False
        for pl in self.placements:
            if _aabb_overlap((x,y,z,dx,dy,dz), (pl.x,pl.y,pl.z,pl.dx,pl.dy,pl.dz)):
                return False
        return True

    def place(self, box_id: str, l: int, w: int, h: int) -> Optional[Placement]:
        # ✅ “平的不要竖起来”：最薄边作为高度（Z）
        thin = min(l, w, h)
        orientations = {perm for perm in set(itertools.permutations((l, w, h), 3))
                        if perm[2] == thin}

        self._clean_extreme_points()
        best, best_score = None, None
        for (dx, dy, dz) in orientations:
            for (x, y, z) in self.extreme_points:
                if not self._fits(x, y, z, dx, dy, dz):
                    continue
                # 简单贴靠评分：优先低/靠后/靠左，其次尽量贴壁/降低顶部
                contacts = (x == 0) + (y == 0) + (z == 0)
                for pl in self.placements:
                    # X 面贴靠
                    if (y < pl.y + pl.dy and y + dy > pl.y and z < pl.z + pl.dz and z + dz > pl.z):
                        if x + dx == pl.x or x == pl.x + pl.dx: contacts += 1
                    # Y 面贴靠
                    if (x < pl.x + pl.dx and x + dx > pl.x and z < pl.z + pl.dz and z + dz > pl.z):
                        if y + dy == pl.y or y == pl.y + pl.dy: contacts += 1
                    # Z 面贴靠
                    if (x < pl.x + pl.dx and x + dx > pl.x and y < pl.y + pl.dy and y + dy > pl.y):
                        if z + dz == pl.z or z == pl.z + pl.dz: contacts += 1

                top_after = max([z + dz] + [p.z + p.dz for p in self.placements]) if self.placements else (z + dz)
                wall_gaps = (self.L - (x + dx)) + (self.W - (y + dy))
                score = (z, y, x, -contacts, top_after, wall_gaps)

                if best_score is None or score < best_score:
                    best_score, best = score, (x, y, z, dx, dy, dz)

        if best is None:
            return None
        x, y, z, dx, dy, dz = best
        pl = Placement(box_id, x, y, z, dx, dy, dz)
        self.placements.append(pl)
        self._add_extreme_points_from(x, y, z, dx, dy, dz)
        return pl

# -------------------- Plotly 可视化 --------------------
def _container_wireframe_traces(L:int,W:int,H:int):
    edges = [
        (0,0,0, L,0,0),(L,0,0, L,W,0),(L,W,0, 0,W,0),(0,W,0, 0,0,0),
        (0,0,H, L,0,H),(L,0,H, L,W,H),(L,W,H, 0,W,H),(0,W,H, 0,0,H),
        (0,0,0, 0,0,H),(L,0,0, L,0,H),(L,W,0, L,W,H),(0,W,0, 0,W,H)]
    traces=[]
    for (x1,y1,z1,x2,y2,z2) in edges:
        traces.append(go.Scatter3d(x=[x1,x2], y=[y1,y2], z=[z1,z2],
                                   mode="lines", line=dict(width=3), name="edge"))
    return traces

def _cuboid_mesh_trace(p: Placement, opacity=0.55):
    verts = [
        (p.x,p.y,p.z),(p.x+p.dx,p.y,p.z),(p.x+p.dx,p.y+p.dy,p.z),(p.x,p.y+p.dy,p.z),
        (p.x,p.y,p.z+p.dz),(p.x+p.dx,p.y,p.z+p.dz),(p.x+p.dx,p.y+p.dy,p.z+p.dz),(p.x,p.y+p.dy,p.z+p.dz)
    ]
    x,y,z = zip(*verts)
    faces = [(0,1,2),(0,2,3),(4,5,6),(4,6,7),
             (0,1,5),(0,5,4),(2,3,7),(2,7,6),
             (1,2,6),(1,6,5),(0,3,7),(0,7,4)]
    i,j,k = zip(*faces)
    return go.Mesh3d(x=x,y=y,z=z,i=i,j=j,k=k,name=p.box_id,
                     opacity=opacity, flatshading=True)

def _export_plotly_html(packer: _ExtremePointPacker, out_html: str, camera_view: str = "iso"):
    cam = {
        "iso":  dict(eye=dict(x=1.6, y=1.6, z=1.0)),
        "iso2": dict(eye=dict(x=-1.6, y=1.6, z=1.0)),
        "top":  dict(eye=dict(x=0.0, y=0.0, z=3.0)),
        "front":dict(eye=dict(x=0.0, y=-2.5, z=1.2)),
        "back": dict(eye=dict(x=0.0, y= 2.5, z=1.2)),
        "left": dict(eye=dict(x= 2.5, y=0.0, z=1.2)),
        "right":dict(eye=dict(x=-2.5, y=0.0, z=1.2)),
    }.get(camera_view, dict(eye=dict(x=1.6, y=1.6, z=1.0)))

    traces = _container_wireframe_traces(packer.L, packer.W, packer.H)
    for p in packer.placements:
        traces.append(_cuboid_mesh_trace(p, opacity=0.55))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title="Interactive 3D layout (drag to rotate / scroll to zoom)",
        scene=dict(
            xaxis_title="X (cm)", yaxis_title="Y (cm)", zaxis_title="Z (cm)",
            xaxis=dict(range=[0, packer.L], showbackground=False, gridcolor="lightgray"),
            yaxis=dict(range=[0, packer.W], showbackground=False, gridcolor="lightgray"),
            zaxis=dict(range=[0, packer.H], showbackground=False, gridcolor="lightgray"),
            aspectmode="manual",
            aspectratio=dict(x=packer.L, y=packer.W, z=packer.H),
            camera=cam,
        ),
        showlegend=False,
        margin=dict(l=0, r=0, t=40, b=0),
    )
    os.makedirs(os.path.dirname(out_html) or ".", exist_ok=True)
    fig.write_html(out_html, include_plotlyjs="cdn", auto_open=False)

# -------------------- 模块级状态 + 单函数 API --------------------
# 默认容器尺寸（cm）
_DEFAULT_CONTAINER = (90, 60, 60)
_PACKER: Optional[_ExtremePointPacker] = None
_BOX_COUNTER = 0

def pack_one_box(
    l:int, w:int, h:int,
    *,
    box_id: Optional[str]=None,
    html_path: str="outputs/layout_interactive.html",
    container: Tuple[int,int,int]=_DEFAULT_CONTAINER,
    reset: bool=False,
    camera: str="iso"
) -> Dict:
    """
    单函数 API：放一个箱子，并更新交互式 HTML。

    参数：
      - l, w, h: 纸箱三边（cm）。会自动强制“最薄边为高度（Z）”的放置策略。
      - box_id: 可选自定义ID；未提供则自动递增生成 B001, B002, ...
      - html_path: 交互式3D布局HTML的输出路径（每次调用都会覆盖更新）
      - container: (L,W,H) 仅在首次或 reset=True 时生效
      - reset: True 时重置容器与已有放置（开始新一轮摆放）
      - camera: 初始视角（"iso" | "iso2" | "top" | "front" | "back" | "left" | "right"）

    返回：
      dict，如：
      {
        "placed": True/False,
        "box_id": "B001",
        "pos": (x,y,z) or None,
        "dims": (dx,dy,dz) or None,
        "used_volume_ratio": 0.123,
        "container": (L,W,H),
        "html": "outputs/layout_interactive.html",
        "reason": "放不下"  # 当 placed=False 时
      }
    """
    global _PACKER, _BOX_COUNTER

    # 初始化或重置
    if _PACKER is None or reset:
        L, W, H = container
        _PACKER = _ExtremePointPacker(L, W, H)
        _BOX_COUNTER = 0

    # 生成 box_id
    if not box_id:
        _BOX_COUNTER += 1
        box_id = f"B{_BOX_COUNTER:03d}"

    # 放置
    pl = _PACKER.place(box_id, int(l), int(w), int(h))
    if pl is None:
        # 仍然更新 HTML（显示当前已有布局）
        _export_plotly_html(_PACKER, html_path, camera_view=camera)
        used_vol = sum(p.dx*p.dy*p.dz for p in _PACKER.placements)
        total_vol = _PACKER.L * _PACKER.W * _PACKER.H
        return {
            "placed": False,
            "box_id": box_id,
            "pos": None,
            "dims": None,
            "used_volume_ratio": used_vol / total_vol if total_vol else 0.0,
            "container": (_PACKER.L, _PACKER.W, _PACKER.H),
            "html": html_path,
            "reason": "放不下"
        }

    # 更新交互 HTML
    _export_plotly_html(_PACKER, html_path, camera_view=camera)

    # 汇总返回
    used_vol = sum(p.dx*p.dy*p.dz for p in _PACKER.placements)
    total_vol = _PACKER.L * _PACKER.W * _PACKER.H
    return {
        "placed": True,
        "box_id": pl.box_id,
        "pos": (pl.x, pl.y, pl.z),
        "dims": (pl.dx, pl.dy, pl.dz),
        "used_volume_ratio": used_vol / total_vol if total_vol else 0.0,
        "container": (_PACKER.L, _PACKER.W, _PACKER.H),
        "html": html_path
    }


if __name__ == "__main__":

    # 第一次调用时可以 reset=True 并设置容器尺寸（不设则默认 90x60x60）
    print(pack_one_box(20,20,5, reset=True, container=(90,50,50),
                    html_path="outputs/layout_interactive.html"))
    print(pack_one_box(20,20,5, html_path="outputs/layout_interactive.html"))
    print(pack_one_box(20,20,5, html_path="outputs/layout_interactive.html"))
    print(pack_one_box(20,20,5, html_path="outputs/layout_interactive.html"))
    print(pack_one_box(20,20,5, html_path="outputs/layout_interactive.html"))
    # print(pack_one_box(26,18,8, html_path="outputs/layout_interactive.html"))
    # print(pack_one_box(24,20,6, html_path="outputs/layout_interactive.html"))
    # ...每次调用后都会覆盖更新同一个 HTML 文件
