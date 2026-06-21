# Reinforcement Learning Project — Ettore Oteri

DQN ablation study (track **VFA-3**): the role of *experience replay* and
*target network* in stabilizing learning, on a course navigation environment
extended with a non-stationary variant.

## Folder structure

```
.
├── rlc/                     
│   ├── envs/
│   │   ├── realistic_microbe.py   #  the base environment (RealisticMicrobeEnv)
│   │   └── wrappers.py            #   NormalizeObs
│   └── utils/
│       └── training.py           #   train / evaluate loop
│
├── code/                     
│   ├── ablation/             
│   │   ├── dqn.py            #     DQNAgent with the use_replay / use_target_net flags
│   │   ├── blooming_microbe.py  #  non-stationary environment (toxin bloom)
│   │   ├── ablation.py       #     orchestration, robust metrics, diagnostics
│   │   └── plots.py          #     shared plotting functions (notebook + report figures)
│   └── results/
│       ├── report/           
│       │   ├── report.tex
│       │   ├── report.pdf
│       │   └── figures/
│       ├── logs/             #   cached results (.pkl)
│       │   ├── ablation_static.pkl
│       │   └── ablation_blooming.pkl
│       └── scripts/          #   execution scripts
│           ├── run_experiments.py
│           └── make_figures.py
│
├── deliverables/             
│   ├── notebook.ipynb                  # notebook
│   └── report.pdf                      
│
└── requirements.txt          # project dependencies
```


## Reproduction

Python environment (3.11) with the dependencies pinned in `requirements.txt`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Then, from the project root:

```bash
python code/results/scripts/run_experiments.py   # regenerate logs/*.pkl  (~1.5 hours on CPU)
python code/results/scripts/make_figures.py      # regenerate the report figures
cd code/results/report && latexmk -pdf report.tex   # regenerate the report PDF
```

The results are already cached in `code/results/logs/`, so `make_figures.py` and the
notebook run without having to retrain.
