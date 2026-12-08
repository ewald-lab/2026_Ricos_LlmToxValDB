#!/bin/bash

# Environment for the knockout comparison
# uv-managed Python: compute nodes do not have the login node's /usr/bin/python3.12
uv venv env-knockout --python=3.12 --managed-python
source env-knockout/bin/activate
uv pip install --no-cache -r requirements.txt
python -m ipykernel install --user --name=env-knockout --display-name "Python (env-knockout)"

echo "To activate later: source env-knockout/bin/activate"
echo "To install a package: uv pip install pkg-name"
echo "To update requirements.txt after installing packages: uv pip freeze > requirements.txt"
