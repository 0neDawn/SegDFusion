import argparse
import importlib
import sys


COMMANDS = {
    "cache": ("priors", "Cache SAM masks and relative depth for both modalities"),
    "train": ("train", "Train the fusion model"),
    "infer": ("infer", "Export fused RGB and floating-point luminance"),
    "evaluate": ("evaluate", "Evaluate exported luminance against the sources"),
}


def main():
    argv = sys.argv[1:]
    if argv and argv[0] in COMMANDS:
        module_name, _ = COMMANDS[argv[0]]
        command = importlib.import_module(f".{module_name}", __package__)
        command.main(argv[1:])
        return
    parser = argparse.ArgumentParser(
        prog="python -m region_depth_fusion",
        description="Infrared–visible fusion with SAM regions and relative depth."
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name, (_, description) in COMMANDS.items():
        subcommands.add_parser(name, help=description)
    parser.parse_args(argv)


if __name__ == "__main__":
    main()

