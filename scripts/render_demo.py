#!/usr/bin/env python3
"""Render a saved MuJoCo flight into a PNG and optional GIF, independently of physics."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"experiments/demo/scene.png")
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--frame", type=int, default=-1)
    args = parser.parse_args()
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw
    from cec.physics import DroneEnvironment
    with np.load(args.trace, allow_pickle=False) as source:
        trace = {k: source[k] for k in source.files}
    metadata_path = args.trace.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    settings = metadata.get("reproducibility", {})
    kwargs = {k: settings[k] for k in ("layout", "obstacle_count") if k in settings}
    env = DroneEnvironment(seed=int(trace["environment_seed"]), **kwargs)
    if "model_xml" in trace:
        env.model = mujoco.MjModel.from_xml_string(str(trace["model_xml"]))
        env.data = mujoco.MjData(env.model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance, camera.azimuth, camera.elevation = 12, 130, -38
    camera.lookat[:] = [0, 0, 1]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    indices = np.linspace(0, len(trace["time"])-1, 120, dtype=int) if args.gif else [args.frame]
    env.model.vis.global_.offwidth = 900
    env.model.vis.global_.offheight = 600
    with mujoco.Renderer(env.model, height=600, width=900) as renderer:
        for index in indices:
            env.data.qpos[:3] = trace["position"][index]
            env.data.qpos[3:7] = trace["orientation"][index]
            mujoco.mj_forward(env.model, env.data)
            camera.lookat[:] = env.position
            renderer.update_scene(env.data, camera)
            picture = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(picture)
            draw.rectangle((0, 0, 900, 38), fill=(18, 25, 34))
            draw.text((15, 12), f"MaleCNS | t={trace['time'][index]:.1f}s | battery={trace['battery'][index]:.1%} | Experiment 01", fill=(230,240,250))
            frames.append(picture)
    frames[-1].save(args.output)
    if args.gif:
        frames[0].save(args.output.with_suffix(".gif"), save_all=True, append_images=frames[1:], duration=100, loop=0)
    env.close()
    print(args.output)

if __name__ == "__main__":
    main()
