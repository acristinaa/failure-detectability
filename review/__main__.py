"""the review app: python -m review [--pilot], then open http://127.0.0.1:5050"""

import argparse

from review.app import create_app

parser = argparse.ArgumentParser(description="Run the review app")
parser.add_argument("--pilot", action="store_true", help="pilot IDs, output in data/pilot/")
args = parser.parse_args()
create_app(pilot=args.pilot).run(host="127.0.0.1", port=5050, debug=False)
