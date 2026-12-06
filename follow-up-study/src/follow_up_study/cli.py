"""Command line entry point."""

import argparse
from dataclasses import fields
from pathlib import Path

from follow_up_study.config import Config

OVERRIDES = (
    "data_dir",
    "model_dir",
    "output_dir",
    "image_size",
    "dtype",
    "strategy",
    "epochs",
    "accumulation",
    "batch_size",
    "max_hours",
    "seed",
    "lora_rank",
    "lora_learning_rate",
    "head_learning_rate",
)


class CommandLine:
    """Translates arguments into a `Config` and one action."""

    def __init__(self) -> None:
        self.parser = argparse.ArgumentParser(prog="follow-up-study")
        commands = self.parser.add_subparsers(dest="command", required=True)
        self._with_settings(
            commands.add_parser("download-model", help="fetch the reviewed model")
        )
        self._with_settings(commands.add_parser("check", help="feasibility check"))
        self._with_settings(commands.add_parser("benchmark", help="speed per batch"))
        synthetic = commands.add_parser("make-synthetic", help="write artificial data")
        synthetic.add_argument("directory", type=Path)
        synthetic.add_argument("--train-count", type=int, default=400)
        synthetic.add_argument("--test-count", type=int, default=100)
        bundle = commands.add_parser("kaggle-bundle", help="write a Kaggle kernel")
        bundle.add_argument("username")
        bundle.add_argument("--job", default="check")
        bundle.add_argument("--name", help="suffix of the kernel name")
        bundle.add_argument("--previous", help="kernel whose outputs are continued")
        bundle.add_argument("--images-per-batch", type=int, default=1)
        for name in ("train", "evaluate"):
            command = self._with_settings(commands.add_parser(name))
            command.add_argument("run", help="name of the run folder")
            command.add_argument("--train-limit", type=int)
            command.add_argument("--val-limit", type=int)
            command.add_argument("--test-limit", type=int)
        commands.choices["train"].add_argument("--resume", action="store_true")
        commands.choices["evaluate"].add_argument("--untrained", action="store_true")
        commands.choices["evaluate"].add_argument(
            "--split", choices=("val", "test"), default="test"
        )

    @staticmethod
    def _with_settings(command: argparse.ArgumentParser) -> argparse.ArgumentParser:
        types = {field.name: field.type for field in fields(Config)}
        for name in OVERRIDES:
            command.add_argument(f"--{name.replace('_', '-')}", type=types[name])
        return command

    def run(self, argv: list[str] | None = None) -> None:
        args = self.parser.parse_args(argv)
        config = Config(
            **{n: v for n in OVERRIDES if (v := getattr(args, n, None)) is not None}
        )
        if args.command == "download-model":
            from follow_up_study.model_files import PinnedModel

            PinnedModel().download(config.model_dir)
        elif args.command == "make-synthetic":
            from follow_up_study.synthetic import SyntheticDataset

            SyntheticDataset(args.directory, args.train_count, args.test_count).create()
        elif args.command == "kaggle-bundle":
            from follow_up_study.kaggle_bundle import KaggleBundle

            bundle = KaggleBundle(
                args.username,
                args.job,
                name=args.name,
                previous=args.previous,
                batch_size=args.images_per_batch,
            )
            print(bundle.write(config.output_dir / "kaggle" / bundle.slug))
        elif args.command == "benchmark":
            from follow_up_study.benchmark import BatchBenchmark

            BatchBenchmark(config).run()
        elif args.command == "check":
            from follow_up_study.feasibility import FeasibilityCheck

            for key, value in FeasibilityCheck(config).run().items():
                print(f"{key}: {value}")
        else:
            from follow_up_study.experiment import Experiment

            experiment = Experiment(config, args.run)
            limits = {
                "train": args.train_limit,
                "val": args.val_limit,
                "test": args.test_limit,
            }
            if args.command == "train":
                experiment.train(limits, resume=args.resume)
            else:
                experiment.evaluate(limits, split=args.split, untrained=args.untrained)


def main() -> None:
    CommandLine().run()
