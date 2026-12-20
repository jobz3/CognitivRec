"""Run the live demo: `uv run python -m cognitiverec.demo`, then open http://127.0.0.1:8010."""

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--seed", type=int, help="Fix the random people, for rehearsing")
    parser.add_argument(
        "--no-images", action="store_true", help="Draw every poster instead of loading free images"
    )
    args = parser.parse_args()

    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    from cognitiverec.config import load_config, resolve_path
    from cognitiverec.data import load_movielens_100k
    from cognitiverec.demo.engine import DemoService
    from cognitiverec.demo.images import load_images
    from cognitiverec.demo.server import DemoApp, serve

    config = load_config("demo")
    print("Loading MovieLens 100K and fitting the models...", flush=True)
    dataset = load_movielens_100k(resolve_path(config, "data"))
    images = {} if args.no_images else load_images()
    service = DemoService(dataset, config, args.seed, images)
    serve(DemoApp(service), args.host, args.port)


if __name__ == "__main__":
    main()
