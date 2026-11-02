import sys
from pathlib import Path
current_dir = Path().resolve()
sys.path.append(current_dir.as_posix().split('mea_experiments')[0] + 'mea_experiments')

from sonogenetics.preprocessing.lib.filepaths import FilePaths
from sonogenetics.preprocessing.lib.extract_triggers import extract_triggers
from sonogenetics.preprocessing.lib.extract_phy_data import extract_phy_data
from sonogenetics.preprocessing.lib.extract_trial_data import extract_trial_data
from sonogenetics.preprocessing.dataset_sessions import dataset_sessions
from sonogenetics.preprocessing.lib.create_dataset_object import create_dataset_object
from sonogenetics.preprocessing.lib.check_recording_and_dataframe_match import check_recording_and_dataframe_match
from sonogenetics.preprocessing.lib.align_trials_and_triggers import align_trials_and_triggers

for sid, s_specs in dataset_sessions.items():

    # Load the filepaths for the dataset
    filepaths = FilePaths(sid)

    if not filepaths.raw_dir.exists():
        print(f'NO RAW DATA FOUND for session {sid}')
        continue

    # # Verify all files are there for this session
    # filepaths.check_data()

    # # Extract stimulation triggers
    if 'laser_trigger_channel' in s_specs.keys():
        laser_trigger_channel = s_specs['laser_trigger_channel']
    else:
        laser_trigger_channel = None

    if 'dmd_trigger_channel' in s_specs.keys():
        dmd_trigger_channel = s_specs['dmd_trigger_channel']
    else:
        dmd_trigger_channel = None

    extract_triggers(filepaths, update=False,
                     visualize_detection=False,
                     recording_numbers_to_skip=s_specs['skip_triggers'],
                     laser_trigger_channel=laser_trigger_channel,
                     dmd_trigger_channel=dmd_trigger_channel)

    # Extract trial data
    extract_trial_data(filepaths)

    if 'align_trials' in s_specs.keys() and s_specs['align_trials']:
        align_trials_and_triggers(filepaths,
                                  update=True,
                                  recording_numbers_to_skip=s_specs['skip_triggers'])
        align_trials = True

    else:
        check_recording_and_dataframe_match(filepaths, s_specs['skip_triggers'])
        align_trials = False

    # Extract manually sorted data
    if filepaths.has_manual_sorted_data:
        extract_phy_data(filepaths, update=False, waveform_extraction=False)
    else:
        print(f'NO SORTED DATA FOUND')


    create_dataset_object(filepaths, include_waveforms=False, 
                          recording_numbers_to_skip=s_specs['skip_triggers'],
                          align_trials=align_trials,
                          )

