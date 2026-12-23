"""
define the sessions for preprocessing here
laser_calib_week: which laser calibration file to use
fiber_connection: ?
local_dir: path to local copy of raw data, for faster reading (can set to None)


"""


dataset_sessions = {
    # r'2025-12-16 rat P23H 3318 A': dict(laser_calib_week='week_49', fiber_connection='',
    #                  local_dir=None, skip_triggers=[]), # Skip triggers are recording numbers
    #                             # to skip
    # r'2025-12-16 rat P23H 3318 B': dict(laser_calib_week='week_49', fiber_connection='',
    #                  local_dir=None, skip_triggers=[]),
    # r'2025-12-17 rat P23H 3153 A': dict(laser_calib_week='week_49', fiber_connection='',
    #                                     local_dir=None, skip_triggers=[])
    # r'2026-01-22 rat LE 9999 A': dict(laser_calib_week='week_49', fiber_connection='',
    #                                 local_dir=None, skip_triggers=[])
    # '2026-05-12 rat LE 1355 A': dict(skip_triggers=[]),
    # '2026-05-12 rat LE 1355 A kilosort': dict(skip_triggers=[]),
    #'2026-07-16 rat LE 9999 A': dict(skip_triggers=[]),

    # NOTE: I IMPLEMENTED THE ANALYSIS FOR CHIRP AND CHECKERBOARD, SO YOU DO NOT HAVE
    # TO SKIP ANY RECORDINGS (UNLESS THERE IS WEIRD DATA IN IT)

    # NOTE: CALIB SHOULD HAVE THE DATE OF THE POWER CALIBRATION FILE YOU WANT TO USE
    '2026-12-04 rat LE 0874 NoVirus B': dict(skip_triggers=[], calib_file='2026-12-21'),
    '2026-12-04 rat LE 0874 NoVirus C': dict(skip_triggers=[], calib_file='2026-12-21'),
    '2026-12-04 rat LE 0874 NoVirus A': dict(skip_triggers=[], calib_file='2026-12-21'),

}