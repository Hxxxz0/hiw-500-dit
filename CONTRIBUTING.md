# Contributing

Use Python 3.12 and install the development environment with
`bash scripts/_install_env.sh` or `pip install -e '.[dev]'` after installing a
compatible PyTorch build.

Before submitting a change, run:

```bash
ruff check lerobot_policy_hiw500_dit scripts tests
pytest -q
bash -n env.sh scripts/*.sh
```

Changes to the bundle producer must preserve schema v1 or introduce a new
explicit schema version together with a matching controller change. Do not add
datasets, checkpoints, credentials, absolute workstation paths, or generated
outputs to Git.
