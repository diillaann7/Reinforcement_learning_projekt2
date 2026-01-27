# Lab CPRL - Project Template (Group XX)

## Running the project

Please provide information how to replicate your experiments here. Which python scripts/notebooks do we have to run?
Please avoid required installations additional to the provided `lock` file.


## Guidelines for project maintenance

Do not delete any of the folders. You may add additional folders as you want.

- Use `uv` for library management. Install the project with the provided `lock` file. No worries, `uv` is easy to use. [Read more.](https://docs.astral.sh/uv/)
- `/docs`: store your documentation/report here.
- `/figures`: store your plots/other figures for documentation here.
- `/logs`: store your agents/logging data here.
- `/src/CPRL`: put reusable code here, that you can access via `import CPRL` in Python.
- `/scripts`: store your python scripts and jupyter notebooks here that use the `CPRL` module.
- `/eval`: Relevant to your agent's performance.

Your trained agent will be evaluated from the specified path provided in `eval/eval_config.json`.
Make sure that the following steps are reproducable on your machine.
1. `uv sync` - initializes the virtual environment in the repos source folder.
2.  `uv run eval/eval.py` - runs the evaluation with the venv. The results are saved in `eval/eval_data.json`.

This means you can add packages to your virtual environment, but make sure you add them to the toml/lock file. Using `uv` to install packages ensures that the toml file is up to date. Also, bear in mind that the evaluation needs to be able to run on a CPU-only setup (you may of course train with a GPU if needed).

## Compute
If you require more compute than your personal hardware, have a look at [Jupyterhub NRW](https://www.jupyterhub.nrw/). It is similar to Google Colab, it hosts a VM for you, including GPU access and it is accessible for RUB students for free and without registration.

## Group information

Please add the information of all group members + your group number here!
- Kirill Salfetnik Kirill.Salfetnik@ruhr-uni-bochum.de
- Emre Onat Emre.Onat@ruhr-uni-bochum.de
- Dilan Othman Dilan.Othman@edu.ruhr-uni-bochum.de

# Agent trainieren
python main.py --method $method --seed $seed

Beispiel: python main.py --method ucb_count --seed 10

# Plots erstellen 
## Option 1: Nur Seeds 0-9 und 1500 Episoden (Standard)
python scripts/plot_results.py

## Option 2: Nur Seeds 10-19 (Neu)
python scripts/plot_results.py --seed_min 10 --seed_max 19 --episodes 800

## Option 3: 1x Seed 0-9, 1x Seed 10-19 (Plot1 - Plot4, Box Plots, Comparison Table)
python scripts/plot_results.py --both

## Option 4: 1x Seed 0-9, 1x Seed 10-19 (Plot1 - Plot4)
python scripts/plot_results.py --both --no_box --no_comparison

# CSV-Datei erstellen
python scripts/analyze_results.py

