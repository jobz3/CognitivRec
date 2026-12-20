"""Run the user study (`serve`), summarise its logs (`analyse`) or delete a participant."""

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Start the study web page")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--data", type=Path, default=Path("study_data"))
    analyse = commands.add_parser("analyse", help="Summarise collected responses")
    analyse.add_argument("--data", type=Path, default=Path("study_data"))
    delete = commands.add_parser("delete", help="Delete one participant's records")
    delete.add_argument("participant")
    delete.add_argument("--data", type=Path, default=Path("study_data"))
    args = parser.parse_args()

    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    from cognitiverec.study.storage import StudyLog

    log = StudyLog(args.data)
    if args.command == "delete":
        print(f"Removed {log.delete_participant(args.participant)} records.")
        return

    from cognitiverec.config import load_config, load_tuned, resolve_path
    from cognitiverec.data import load_movielens_100k

    config = load_config("stage3_trust")
    dataset = load_movielens_100k(resolve_path(config, "data"))
    if args.command == "analyse":
        from cognitiverec.study.analysis import summary

        result = summary(log, dataset)
        if result["events"].empty:
            print("No completed responses yet.")
            return
        print(result["by_arm"].round(3).to_string(index=False))
        for key in ("near_vs_exploit", "far_vs_exploit", "near_vs_far"):
            print(f"{key}: {result[key]}")
        return

    from cognitiverec.study.server import StudyApp
    from cognitiverec.study.server import serve as run_server
    from cognitiverec.study.session import StudyConfig

    params = load_tuned(config, "cognitive")["model_c"]
    run_server(StudyApp(dataset, params, StudyConfig(), log), args.host, args.port)


if __name__ == "__main__":
    main()
