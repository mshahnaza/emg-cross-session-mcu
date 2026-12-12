import os
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, iirnotch, sosfilt, tf2sos
from .data import window_sums
from .models import zfit, zapply, new_model, acc
from .quantization import quantize_mlp
from .calibration import run_methods

FS_GRAB = 2048
WIN_GRAB = int(0.200 * FS_GRAB)
STEP_GRAB = int(0.050 * FS_GRAB)
FOREARM_CH = list(range(16))
N_GESTURES = 16
N_TRIALS = 7


def make_grab_filter():
    sos_bp = butter(4, [20, 450], btype='bandpass', fs=FS_GRAB, output='sos')
    b, a = iirnotch(60, Q=30, fs=FS_GRAB)
    return np.vstack([sos_bp, tf2sos(b, a)])


SOS_GRAB = make_grab_filter()


def extract_trial(emg):
    x = sosfilt(SOS_GRAB, emg[:, FOREARM_CH], axis=0)
    starts = np.arange(0, len(x) - WIN_GRAB + 1, STEP_GRAB)
    mav = window_sums(np.abs(x), starts, WIN_GRAB) / WIN_GRAB
    rms = np.sqrt(window_sums(x ** 2, starts, WIN_GRAB) / WIN_GRAB)
    d = np.vstack([np.zeros((1, x.shape[1])), np.abs(np.diff(x, axis=0))])
    wl = window_sums(d, starts + 1, WIN_GRAB - 1)
    z = np.vstack([np.zeros((1, x.shape[1])), (x[1:] * x[:-1] < 0).astype(float)])
    zc = window_sums(z, starts + 1, WIN_GRAB - 1)
    return np.hstack([mav, rms, wl, zc]).astype(np.float32)


def load_grabmyo_subject(root_dir, subject):
    sessions = {}
    for sess in [1, 2, 3]:
        sess_dir = os.path.join(root_dir, f'Session{sess}', f'session{sess}_participant{subject}')
        Xs, ys, rs = [], [], []
        for g in range(1, N_GESTURES + 1):
            for t in range(1, N_TRIALS + 1):
                rec_name = os.path.join(sess_dir, f'session{sess}_participant{subject}_gesture{g}_trial{t}')
                sig, _ = wfdb.rdsamp(rec_name)
                feat = extract_trial(sig)
                Xs.append(feat)
                ys.append(np.full(len(feat), g - 1, dtype=int))
                rs.append(np.full(len(feat), t, dtype=int))
        sessions[sess] = {'X': np.vstack(Xs), 'y': np.concatenate(ys), 'rep': np.concatenate(rs)}
    return sessions


def evaluate_grabmyo_subject(sessions, subject):
    X1, y1 = sessions[1]['X'], sessions[1]['y']
    mu1, sd1 = zfit(X1)
    X1_n = zapply(X1, mu1, sd1)
    std_mlp = new_model('MLP').fit(X1_n, y1)
    q = quantize_mlp(std_mlp, X1_n)

    rows = []
    for sess in [2, 3]:
        X, y, r = sessions[sess]['X'], sessions[sess]['y'], sessions[sess]['rep']
        test = r >= 4
        mu_r, sd_r = zfit(X[r <= 3])
        ret_mlp = new_model('MLP').fit(zapply(X[r <= 3], mu_r, sd_r), y[r <= 3])
        ret_acc = acc(ret_mlp, zapply(X[test], mu_r, sd_r), y[test])

        for b in [1, 2]:
            cal = r <= b
            mu_c, sd_c = zfit(X[cal])
            res = run_methods(q, zapply(X[test], mu1, sd1), zapply(X[cal], mu_c, sd_c), y[cal],
                              zapply(X[test], mu_c, sd_c), y[test])
            for method, (af, ai) in res.items():
                rows.append([subject, sess, b, method, round(af, 2), round(ai, 2), round(ret_acc, 2)])
    return pd.DataFrame(rows, columns=['Subject', 'Session', 'Budget (trials)', 'Method', 'Float32', 'INT8', 'Retrained (trials 1-3)'])