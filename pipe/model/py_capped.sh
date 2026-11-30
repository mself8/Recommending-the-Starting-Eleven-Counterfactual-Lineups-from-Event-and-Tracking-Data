#!/usr/bin/env bash
# Python stand-in so that train_points.py, when launched by leak_check.py, also runs under the same memory cap (passed through the PY environment variable)
exec ${PYTHON:-python} ${REPO_ROOT:?}/pipe/model/capped.py "$@"
