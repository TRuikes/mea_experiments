import pandas as pd
from BU_hydrogel.preprocessing.lib.filepaths import FilePaths
import numpy as np
import json


def extract_trial_data(filepaths: FilePaths, power_calibration_file: str):

    # Make sure the power calibration dir exists
    assert filepaths.power_calibration_dir.exists()
    power_calib_f = None
    for f in filepaths.power_calibration_dir.iterdir():
        if power_calibration_file in f.name:
            power_calib_f = f
    assert power_calib_f is not None, f'couldnt find power calibration file'

    # Load power calibration data
    with open(power_calib_f, "r", encoding="utf-8") as file:
        power_calib_data = json.load(file)
    new_data = {k: {} for k in power_calib_data.keys()}

    # convert keys to integers
    for k, v in power_calib_data.items():

        for k2, v2 in v.items():
            if k2 == 'metadata':
                continue
            new_data[k][int(k2)] = {}
            for k3, v3 in v2.items():
                new_data[k][int(k2)][int(k3)] = v3
    power_calib_data = new_data

    if len(filepaths.raw_trials) == 1:
        df = pd.read_csv(filepaths.raw_trials[0], index_col=0, header=0)
    else:
        dataframes = []
        for f in filepaths.raw_trials:
            df_read = pd.read_csv(f, index_col=0, header=0)
            if df_read.shape[1] == 0:
                df_read = pd.read_csv(f, index_col=0, header=0, delimiter=';')
            df_read = df_read.loc[pd.notna(df_read.index)]
            df_read['rec_file'] = f
            dataframes.append(df_read)
        df = pd.concat(dataframes, ignore_index=True)

    if df.shape[1] == 0:  # use another delimiter
        df = pd.read_csv(
            filepaths.raw_trials[0], index_col=0, header=0,
            delimiter=';'
        )
        print(f'EXTRACT TRIAL DATA: SHOULD CHEC KTHIS')

    train_i = 0
    df = df.reset_index(drop = True)

    for i, r in df.iterrows():

        tid = f'tid_{filepaths.sid}_{train_i:03d}'
        df.at[i, 'train_id_index'] = tid
        df.at[i, 'train_id'] = tid
        train_i += 1

        rec_nr = r['Recording Number']
        recording_name = None

        for rr in filepaths.recording_names:
            if f'_{rec_nr:01.0f}_' in rr:
                recording_name = rr

        if recording_name is None:
            break


        assert recording_name is not None

        df.at[i, 'recording_name'] = recording_name

    df.set_index('train_id_index', inplace=True)

    for rec_name, df_rec in df.groupby('recording_name'):
        ri = 0
        for i, r in df_rec.iterrows():
            df.at[i, 'rec_train_i'] = ri
            ri += 1

    # Add x,y position of laser to data
    mea_position = pd.read_csv(filepaths.mea_position_file, index_col=0, header=0)
    for i, r in df.iterrows():
        if pd.isna(r.electrode):
            if 'dmd' or 'light' in r.protocol:
                continue
            else:
                raise ValueError('error??')
        p = mea_position.loc[r.electrode]
        df.at[i, 'laser_x'] = p.x
        df.at[i, 'laser_y'] = p.y

    for i, r in df.iterrows():

        cb = r['Connected Fibers']
        att = r['Attenuators']
        dac_voltage = r.laser_power  # voltage send to the controller, use calibration file to find power
        laser_prr = r.laser_pulse_repetition_rate  # Hz

        if cb == 'C2':
            fiber_diameter = 200 / 1e3 # um , diameter of laser fiber guide
            spot_diameter = 300 / 1e3  # mm, diameter of laser beam on implant

            calib_key = f'{cb}-{att}'  # key composed of fiber ID + attenuator to index into calibration data
        else:
            raise ValueError(f'add this fiber to if statement: {cb}')

        assert laser_prr in power_calib_data[calib_key].keys(), f'prr: {laser_prr} Hz not in calibration data'
        assert dac_voltage in power_calib_data[calib_key][laser_prr].keys(), (f'V: {dac_voltage:.0f} dBm not in calibration data'
                                                                                       f'')
        laser_power = power_calib_data[calib_key][laser_prr][dac_voltage]  # mW

        df.at[i, 'dac_voltage'] = dac_voltage
        df.at[i, 'laser_pulse_repetition_rate'] = laser_prr

        spot_area = np.pi * (spot_diameter / 2) ** 2
        irradiance = laser_power / spot_area  # mW/mm2
        laser_e_pulse = laser_power / (laser_prr/1e3)   # uJ

        df.at[i, 'laser_dac_voltage'] = dac_voltage
        df.at[i, 'laser_power'] = laser_power
        df.at[i, 'fiber_diameter'] = fiber_diameter
        df.at[i, 'laser_irradiance'] = irradiance
        df.at[i, 'laser_e_pulse'] = laser_e_pulse
        df.at[i, 'laser_spot_diameter'] = spot_diameter
        df.at[i, 'laser_spot_area'] = spot_area


    for i, r in df.iterrows():
        if 'dmd_burst_duration' in r.keys() and pd.notna(r.dmd_burst_duration) and r.dmd_burst_duration > 0:
            df.at[i, 'has_dmd'] = True
        else:
            df.at[i, 'has_dmd'] = False

        if 'laser_burst_duration' in r.keys() and pd.notna(r.laser_burst_duration) and r.laser_burst_duration > 0:
            df.at[i, 'has_laser'] = True
        else:
            df.at[i, 'has_laser'] = False


    # Insert a trial for each chirp/checkerboard recording
    n_rec = len(filepaths.recording_names)
    chirp_tick, chck_tick = 0, 0
    for rec_i, rec_id in enumerate(filepaths.recording_names):
        if rec_id not in df.recording_name.unique():
            if rec_i >= n_rec:
                raise ValueError('implement this')
            else:
                next_rec = None
                for next_rec in filepaths.recording_names[rec_i:]:
                    if next_rec in df.recording_name.unique():
                        break

                assert next_rec is not None
                if 'checkerboard' in rec_id:
                    train_id = f'check_{chck_tick:02d}'
                    protocol_name = 'checkerboard'
                    chck_tick += 1
                elif 'chirp' in rec_id:
                    train_id = f'chirp_{chck_tick:02d}'
                    protocol_name = 'chirp'
                    chirp_tick += 1
                # next_rec = filepaths.recording_names[rec_i + 1]

                tid = df.query(f'recording_name == "{next_rec}"').index.values[0]
                pos = df.index.get_loc(tid)

                # recording name should follow convention: rec_NR_yadayadayada
                rec_nr = int(rec_id.split('_')[1])

                new_row = {
                    'has_dmd': True,
                    'has_laser': False,
                    'protocol_name': protocol_name,
                    'recording_name': rec_id,
                    'train_id': train_id,
                    'Recording Number': rec_nr,
                    'dmd_burst_count': 1,
                }
                new_row_df = pd.DataFrame([new_row], index=[train_id])

                df = pd.concat([
                    df.iloc[:pos],
                    new_row_df,
                    df.iloc[pos:]
                ])


    df.to_csv(filepaths.proc_pp_trials)