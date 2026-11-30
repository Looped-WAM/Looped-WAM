"""Start either stage of Looped-WAM training."""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stage1", "stage2"))
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        parser.print_help()
        return
    stage = parser.parse_args(sys.argv[1:2]).stage
    if stage == "stage1":
        from .stage1 import main as run
    else:
        from .stage2 import main as run
    run(sys.argv[2:])


if __name__ == "__main__":
    main()
