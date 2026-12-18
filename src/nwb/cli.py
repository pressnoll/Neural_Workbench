import argparse

from . import __version__


def main() -> None:
    parser = argparse.ArgumentParser(prog="nwb")
    parser.add_argument("--version", action="version", version=f"nwb {__version__}")
    parser.parse_args()
    parser.print_help()
