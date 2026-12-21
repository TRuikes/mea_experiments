from sonogenetics.preprocessing.params import (data_sample_rate, data_type, data_nb_channels,
                                         data_trigger_channels, data_voltage_resolution,
                                         data_trigger_thresholds)
from sonogenetics.preprocessing.lib.filepaths import FilePaths
import utils
from tqdm import tqdm
import numpy as np


def extract_triggers(filepaths: FilePaths, update=False, visualize_detection=False,
                     recording_numbers_to_skip=None, laser_trigger_channel=None, dmd_trigger_channel=None):
    print('\nProcessing trigger data')

    if filepaths.proc_pp_triggers.exists() and not update:
        print(f'\ttriggers already extracted')
        return

    trigger_data = {}

    for rec in filepaths.recording_names:

        SKIP_RECORDING = False
        if recording_numbers_to_skip is not None:
            for nr in recording_numbers_to_skip:
                if f'_{nr:.0f}_' in rec:
                    print(f'\tskipping recording {rec}')
                    SKIP_RECORDING = True

        if SKIP_RECORDING:
            continue

        print(f'\n\n\treading recording: {rec}')

        trigger_data[rec] = {}

        # Load the recording file
        recname = filepaths.raw_dir / f'{rec}.raw'

        data = np.memmap(recname, dtype=data_type)
        n_samples = int(data.size / data_nb_channels)
        rec_duration = (n_samples / data_sample_rate) / 60  # [min]

        print(f'\t\treading data ({rec_duration:.0f} min)')

        trigger_types = ['dmd', 'laser']
        # if 'PA' in rec or 'pa' in rec:
        #     trigger_types.append('laser')
        #
        # if 'DMD' in rec or 'dmd' in rec:
        #     trigger_types.append('dmd')

        assert len(trigger_types) > 0, 'no trigger types found!'

        for trigger_type in trigger_types:

            if trigger_type == 'laser':
                if laser_trigger_channel is not None:
                    trigger_channel = laser_trigger_channel
                else:
                    trigger_channel = data_trigger_channels[trigger_type]

            elif trigger_type == 'dmd':
                if dmd_trigger_channel is not None:
                    trigger_channel = dmd_trigger_channel
                else:
                    trigger_channel = data_trigger_channels[trigger_type]
            else:
                raise ValueError('error!')

            print(f'\t\t\treading {trigger_type}')

            trigger_high = np.array([])

            # Define indices of current channel in data object
            channel_index = np.arange(trigger_channel - 1, data.size, data_nb_channels)

            # Load the data into memory in chunks
            chunksize_s = 10
            chunksize = chunksize_s * data_sample_rate
            n_chunks = int(np.ceil(channel_index.size / chunksize))

            if visualize_detection:
                print(f'\t\t\tsaving figures in {filepaths.proc_pp_figure_output}')

            for i in tqdm(range(n_chunks), desc=f'\t\t\treading chunks'):
                i0 = int(i * chunksize)
                i1 = int(i0 + chunksize)
                if i1 > channel_index.size - 1:
                    i1 = channel_index.size - 1

                # Read data
                chdata = data[channel_index[i0:i1]]

                # Convert data to voltage
                chdata = chdata.astype(float)
                chdata = chdata - np.iinfo('uint16').min + np.iinfo('int16').min
                chdata = chdata * data_voltage_resolution

                # Detect trigger onsets
                if trigger_type == 'laser':
                    threshold = data_trigger_thresholds['laser']
                elif trigger_type == 'dmd':
                    if rec == 'rec_3_B_20260708_pa_dmd_timing_full_field_RSCPP_CNQX':
                        threshold = 2500
                    else:
                        threshold = data_trigger_thresholds['dmd']
                else:
                    raise ValueError('error!')


                idx = np.where(chdata > threshold)[0]
                t = ((idx + i0) / data_sample_rate) * 1e3  # [ms]

                if idx.size > 0:
                    trigger_high = np.concat([trigger_high, t])

                if visualize_detection and trigger_type != 'laser':
                    # Plot trigger onsets
                    x = (np.arange(i0, i1, 1) / data_sample_rate)
                    subsample_idx = np.arange(0, x.size, 1).astype(int)

                    fig = utils.simple_fig(width=1, height=1, n_rows=1, n_cols=1)

                    fig.add_scatter(x=x[subsample_idx], y=chdata[subsample_idx], mode='lines', line=dict(color='black', width=1),
                                    showlegend=False, row=1, col=1)

                    fig.add_scatter(x=[x[0], x[-1]], y=np.ones(2) * threshold, mode='lines',
                                    line=dict(color='red', width=1),
                                    showlegend=False, row=1, col=1)

                    if idx.size > 0:
                        fig.add_scatter(
                            x=x[idx], y=chdata[idx], mode='markers', marker=dict(color='green', size=1),
                            showlegend=False, row=1, col=1,
                        )

                    xticks = np.arange(i0/data_sample_rate, i1/data_sample_rate, 2)
                    xticks = [f'{xx:.0f}' for xx in xticks]
                    fig.update_xaxes(tickvals=xticks, title_text=f'time [s]')
                    fig.update_yaxes(tickvals=np.arange(0, 500, 4500), title_text='voltage [mV]')
                    savename = filepaths.proc_pp_figure_output / 'triggers' / rec / trigger_type / f'{i}'
                    utils.save_fig(fig, savename, display=False, verbose=False, backend='image')

            if trigger_high.size == 0:
                print(f'\t\t\t{rec} does not have {trigger_type}')
                continue

            # Process laser trigger times
            dt = np.diff(trigger_high)  # time difference between triggers, in ms
            idx = np.where(np.diff(trigger_high) > 0.08)
            np.diff(trigger_high[idx[:4]])

            max_noise_dropout = 15

            burst_onsets_idx = np.concatenate([np.array([0]), np.where(dt > max_noise_dropout)[0] + 1])
            burst_offsets_idx = np.concatenate([np.where(dt > max_noise_dropout)[0], np.array([-1])])
            burst_onsets = trigger_high[burst_onsets_idx]
            burst_offsets = trigger_high[burst_offsets_idx]

            burst_durations = burst_offsets - burst_onsets

            bd = np.round(burst_durations, 0)

            if trigger_type == 'laser':
                # The new laser has a pulse high when connected to PC,
                # this pulse is about 900 ms. Since stimulation is < 100 ms,
                # we can use 200 ms as a filter
                idx = burst_durations < 200
                burst_onsets = burst_onsets[idx]
                burst_offsets = burst_offsets[idx]
                dt_bo = np.diff(burst_onsets)
                train_onsets_idx = np.concatenate([np.array([0]), np.where(dt_bo > 2000)[0] + 1])
                train_onsets = burst_onsets[train_onsets_idx]


                # Pathc recording
                if rec == 'rec_2_B_20260708_pa_dmd_timing_full_field':
                    # Only include trains with 30 repeats
                    valid_train_onsets = []
                    valid_train_offsets = []
                    for ti in range(train_onsets.size):
                        if ti == train_onsets.size -1:
                            t1 = burst_offsets[-1] + 1
                        else:
                            t1 = train_onsets[ti+1]

                        idx = np.where((burst_onsets >= train_onsets[ti]) & (burst_onsets < t1))[0]

                        if idx.size == 30:
                            valid_train_onsets.append(train_onsets[ti])
                            valid_train_offsets.append(t1)

                    valid_burst_onsets, valid_burst_offsets = [], []
                    for t0, t1 in zip(valid_train_onsets, valid_train_offsets):
                        idx = np.where((burst_onsets >= t0) & (burst_onsets < t1))[0]
                        assert len(idx) == 30
                        valid_burst_onsets.append(burst_onsets[idx])
                        valid_burst_offsets.append(burst_offsets[idx])

                    valid_burst_onsets = np.hstack(valid_burst_onsets)
                    valid_burst_offsets = np.hstack(valid_burst_offsets)

                    train_onsets = np.hstack(valid_train_onsets)
                    burst_onsets = valid_burst_onsets
                    burst_offsets = valid_burst_offsets
                train_offsets = np.array([-99])


            else:
                trial_onsets_idx = np.concatenate([np.array([0]), np.where(dt > 1500)[0] + 1])
                train_onsets = trigger_high[trial_onsets_idx]

                if 'checkerboard' in rec or 'chirp' in rec:
                    if rec == 'rec_2_B_20260915_dmd_chirp':
                        assert len(train_onsets) == 2
                    else:
                        assert len(train_onsets) == 1
                    train_offsets = np.array([trigger_high[-1]])
                else:
                    train_offsets = np.array([-99])

            print(f'\n\t\tRESULTS EXTRACT TRIGGER {trigger_type}')

            if 'checkerboard' in rec or 'chirp' in rec:
                print(f'\t\tonset: {train_onsets[0] / (1e3 *60)} min, offset: {train_offsets[0] / (1e3 * 60)} min')
            else:
                print(f'\t\tn train: {train_onsets.size}')
                print(f'\t\tn burst: {burst_onsets.size}\n\n')

            trigger_data[rec][trigger_type] = dict(
                train_onsets=train_onsets,
                train_offsets=train_offsets,
                burst_onsets=burst_onsets,
                burst_offsets=burst_offsets,
            )

    utils.store_nested_dict(filepaths.proc_pp_triggers, trigger_data)