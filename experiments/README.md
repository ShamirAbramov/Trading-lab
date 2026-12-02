Experiments run on GitHub Actions via `.github/workflows/experiment.yml` (real market data; the local
sandbox cannot reach data providers). Each script writes results to `out/` (uploaded as an artifact).
Dispatch: `gh api -X POST repos/ShamirAbramov/Trading-lab/actions/workflows/experiment.yml/dispatches -f ref=<branch> -f inputs[script]=experiments/x.py`
