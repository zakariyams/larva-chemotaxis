"""One-command dashboard launcher."""
import argparse

import uvicorn

parser = argparse.ArgumentParser(description="Fruit Fly Navigation Lab")
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8000)
args = parser.parse_args()
uvicorn.run("dashboard.server:app", host=args.host, port=args.port)
