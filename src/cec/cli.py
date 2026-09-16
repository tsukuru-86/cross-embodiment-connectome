"""Command-line entry points for Experiment 01."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .runner import DEFAULT_CONNECTOME, make_brain, run_benchmark, run_comparison, run_episode
from .visualization import plot_trajectory, replay_trace, run_live


CONTROLLERS = ("random", "heuristic", "malecns-fixed", "malecns-plastic")
LAYOUTS = ("mixed", "warehouse", "slalom")


def _episode_arguments(parser: argparse.ArgumentParser, *, default_seconds: float) -> None:
    parser.add_argument("--controller", choices=CONTROLLERS, default="malecns-fixed")
    parser.add_argument("--seconds", type=float, default=default_seconds)
    parser.add_argument("--seed", type=int, default=11, help="brain random seed")
    parser.add_argument("--env-seed", type=int, default=None, help="environment seed (defaults to --seed)")
    parser.add_argument("--control-dt", type=float, default=0.05)
    parser.add_argument("--physics-dt", type=float, default=0.005)
    parser.add_argument("--battery", type=float, default=1.0, help="initial battery fraction")
    parser.add_argument("--layout", choices=LAYOUTS, default="mixed")
    parser.add_argument("--obstacles", dest="obstacle_count", type=int, default=24, help="number of obstacle geoms")
    parser.add_argument("--flight-profile", choices=("standard", "agile"), default="standard")
    parser.add_argument("--connectome", type=Path, default=DEFAULT_CONNECTOME)
    parser.add_argument("--output", type=Path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cec",
        description="Cross-Embodiment Connectome — MuJoCo Experiment 01",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="run one headless episode")
    _episode_arguments(demo, default_seconds=60.0)
    demo.set_defaults(output=Path("experiments/demo"))
    demo.add_argument("--learn", action=argparse.BooleanOptionalAction, default=None)
    demo.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)

    compare = commands.add_parser("compare", help="paired multi-seed scientific comparison")
    compare.add_argument("--seconds", type=float, default=60.0)
    compare.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    compare.add_argument("--train-episodes", type=int, default=3)
    compare.add_argument("--eval-episodes", type=int, default=3)
    compare.add_argument("--control-dt", type=float, default=0.05)
    compare.add_argument("--physics-dt", type=float, default=0.005)
    compare.add_argument("--layout", choices=LAYOUTS, default="mixed")
    compare.add_argument("--obstacles", dest="obstacle_count", type=int, default=24)
    compare.add_argument("--flight-profile", choices=("standard", "agile"), default="standard")
    compare.add_argument("--connectome", type=Path, default=DEFAULT_CONNECTOME)
    compare.add_argument("--output", type=Path, default=Path("experiments/comparison"))
    compare.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)

    live = commands.add_parser("live", help="open a real-time MuJoCo viewer")
    _episode_arguments(live, default_seconds=600.0)
    live.set_defaults(output=None, flight_profile="agile")
    live.add_argument("--fps", type=float, default=30.0, help="independent viewer refresh rate")
    live.add_argument("--realtime-factor", type=float, default=1.0)
    live.add_argument("--learn", action=argparse.BooleanOptionalAction, default=None)

    benchmark = commands.add_parser("benchmark", help="measure RTF, CPU, and memory")
    _episode_arguments(benchmark, default_seconds=20.0)
    benchmark.set_defaults(output=Path("experiments/benchmark"))
    benchmark.add_argument("--profile", action="store_true", help="write cProfile reports")

    replay = commands.add_parser("replay", help="replay or plot a saved trace")
    replay.add_argument("trace", type=Path)
    replay.add_argument("--viewer", action="store_true", help="open an interactive MuJoCo viewer")
    replay.add_argument("--speed", type=float, default=1.0)
    replay.add_argument("--output", type=Path)
    return parser


def _print_json(payload) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "demo":
        env_seed = arguments.seed if arguments.env_seed is None else arguments.env_seed
        brain = make_brain(
            arguments.controller,
            seed=arguments.seed,
            connectome_path=arguments.connectome,
        )
        learn = arguments.controller == "malecns-plastic" if arguments.learn is None else arguments.learn
        result = run_episode(
            brain,
            controller_name=arguments.controller,
            brain_seed=arguments.seed,
            env_seed=env_seed,
            seconds=arguments.seconds,
            control_dt=arguments.control_dt,
            physics_dt=arguments.physics_dt,
            battery=arguments.battery,
            layout=arguments.layout,
            obstacle_count=arguments.obstacle_count,
            flight_profile=arguments.flight_profile,
            learn=learn,
            output_dir=arguments.output,
        )
        if arguments.plot and result.trace_path is not None:
            plot_trajectory(result.trace_path, arguments.output / "trajectory.png")
        payload = dict(result.metrics)
        payload["trace_path"] = str(result.trace_path) if result.trace_path else None
        payload["metrics_path"] = str(result.metrics_path) if result.metrics_path else None
        _print_json(payload)
        return 0

    if arguments.command == "compare":
        summary = run_comparison(
            seeds=arguments.seeds,
            train_episodes=arguments.train_episodes,
            eval_episodes=arguments.eval_episodes,
            seconds=arguments.seconds,
            control_dt=arguments.control_dt,
            physics_dt=arguments.physics_dt,
            layout=arguments.layout,
            obstacle_count=arguments.obstacle_count,
            flight_profile=arguments.flight_profile,
            connectome_path=arguments.connectome,
            output_dir=arguments.output,
            plot=arguments.plot,
        )
        _print_json(summary)
        return 0

    if arguments.command == "live":
        env_seed = arguments.seed if arguments.env_seed is None else arguments.env_seed
        brain = make_brain(
            arguments.controller,
            seed=arguments.seed,
            connectome_path=arguments.connectome,
        )
        learn = arguments.controller == "malecns-plastic" if arguments.learn is None else arguments.learn
        result = run_live(
            brain,
            brain_seed=arguments.seed,
            env_seed=env_seed,
            seconds=arguments.seconds,
            control_dt=arguments.control_dt,
            physics_dt=arguments.physics_dt,
            battery=arguments.battery,
            layout=arguments.layout,
            obstacle_count=arguments.obstacle_count,
            flight_profile=arguments.flight_profile,
            render_fps=arguments.fps,
            realtime_factor=arguments.realtime_factor,
            learn=learn,
        )
        _print_json(result)
        return 0

    if arguments.command == "benchmark":
        env_seed = arguments.seed if arguments.env_seed is None else arguments.env_seed
        brain = make_brain(
            arguments.controller,
            seed=arguments.seed,
            connectome_path=arguments.connectome,
        )
        result = run_benchmark(
            brain,
            output_dir=arguments.output,
            profile=arguments.profile,
            controller_name=arguments.controller,
            brain_seed=arguments.seed,
            env_seed=env_seed,
            seconds=arguments.seconds,
            control_dt=arguments.control_dt,
            physics_dt=arguments.physics_dt,
            battery=arguments.battery,
            layout=arguments.layout,
            obstacle_count=arguments.obstacle_count,
            flight_profile=arguments.flight_profile,
            learn=False,
        )
        _print_json(result.metrics)
        return 0

    if arguments.command == "replay":
        output = replay_trace(
            arguments.trace,
            viewer=arguments.viewer,
            speed=arguments.speed,
            output_path=arguments.output,
        )
        if output is not None:
            print(output)
        return 0
    raise AssertionError(f"unhandled command {arguments.command}")


if __name__ == "__main__":
    raise SystemExit(main())
