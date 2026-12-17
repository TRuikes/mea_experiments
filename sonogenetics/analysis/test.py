import sys
from pathlib import Path

current_dir = Path().resolve()
sys.path.append(current_dir.parent.parent.as_posix())
import os

# %% General setup
import pandas as pd
from sonogenetics.analysis.lib.data_io import DataIO

import utils
import numpy as np
from sonogenetics.project_colors import ProjectColors
from sonogenetics.analysis.lib.analysis_params import dataset_dir, figure_dir_analysis

# Load data
if not os.path.exists(figure_dir_analysis):
    os.makedirs(figure_dir_analysis)

data_io = DataIO(dataset_dir)
session_id = '2026-10-22 rat LE 2430 NoVirus A'

figure_dir_analysis = figure_dir_analysis / session_id
data_io.load_session(session_id, load_pickle=True, load_waveforms=False)
data_io.dump_as_pickle()