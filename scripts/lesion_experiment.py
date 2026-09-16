#!/usr/bin/env python3
"""Paired circuit interventions on the same seed/scene; not causal proof of behavior."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from cec.brain import MaleCNSBrain
from cec.runner import run_episode

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes",type=int,default=10)
    parser.add_argument("--seconds",type=float,default=30)
    parser.add_argument("--population",choices=["visual","navigation","descending","intermediate"],default="visual")
    parser.add_argument("--output",type=Path,default=ROOT/"experiments/lesion")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for episode in range(args.episodes):
        for disabled in [False,True]:
            brain=MaleCNSBrain(ROOT/"data/processed/malecns_v1.npz",seed=100+episode)
            if disabled:
                brain.set_disabled(np.flatnonzero(brain.groups==args.population))
            result=run_episode(brain,controller_name=f"{args.population}-silenced" if disabled else "normal",
                               brain_seed=100+episode,env_seed=7000+episode,seconds=args.seconds,
                               output_dir=args.output/"traces",episode_index=episode)
            rows.append(result.metrics)
    metrics=["collision_count","explored_area_m2","episode_duration_s","distance_travelled_m","cumulative_reward"]
    summary={"population":args.population,"episodes_per_condition":args.episodes,"seconds":args.seconds,
             "note":"Paired interventions; anatomical pathway dependence does not alone demonstrate adaptive navigation.",
             "conditions":{label:{key:float(np.mean([r[key] for r in rows if r["controller"]==label])) for key in metrics}
                           for label in ["normal",f"{args.population}-silenced"]},"episodes":rows}
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary["conditions"],indent=2))

if __name__=="__main__":
    main()
