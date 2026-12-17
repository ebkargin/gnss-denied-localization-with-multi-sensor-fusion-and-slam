from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "src"))

from gdsim.world import build_world

WALL_THICKNESS = 0.1
WALL_HEIGHT = 2.0

HEADER = """<?xml version="1.0"?>
<sdf version="1.6">
  <world name="{name}">
    <physics type="ode">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>500</real_time_update_rate>
    </physics>
    <scene>
      <ambient>0.6 0.6 0.6 1</ambient>
      <background>0.85 0.88 0.92 1</background>
      <shadows>false</shadows>
    </scene>
    <include><uri>model://sun</uri></include>
    <include><uri>model://ground_plane</uri></include>
    <gui>
      <camera name="user_camera">
        <pose>55 -35 75 0 0.95 1.5708</pose>
      </camera>
    </gui>
    <model name="{name}_walls">
      <static>true</static>
      <link name="walls">
"""

FOOTER = """      </link>
    </model>
  </world>
</sdf>
"""

BOX = """        <collision name="c{i}">
          <pose>{x:.4f} {y:.4f} {z:.3f} 0 0 {yaw:.6f}</pose>
          <geometry><box><size>{l:.4f} {t:.3f} {h:.3f}</size></box></geometry>
        </collision>
        <visual name="v{i}">
          <pose>{x:.4f} {y:.4f} {z:.3f} 0 0 {yaw:.6f}</pose>
          <geometry><box><size>{l:.4f} {t:.3f} {h:.3f}</size></box></geometry>
          <material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse></material>
        </visual>
"""


def export(name: str = "industrial_hall") -> str:
    world = build_world(name)
    parts = [HEADER.format(name=name)]
    for i, (x1, y1, x2, y2) in enumerate(world.segments):
        length = float(np.hypot(x2 - x1, y2 - y1)) + WALL_THICKNESS
        parts.append(BOX.format(i=i, x=(x1 + x2) / 2, y=(y1 + y2) / 2, z=WALL_HEIGHT / 2,
                                yaw=np.arctan2(y2 - y1, x2 - x1), l=length,
                                t=WALL_THICKNESS, h=WALL_HEIGHT, c="0.55 0.57 0.6"))
    parts.append(FOOTER)
    return "".join(parts)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "worlds" / "industrial_hall.world"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(export(), encoding="utf-8")
    print(f"wrote {out}")
