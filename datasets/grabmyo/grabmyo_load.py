import os
import re
import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter, iirnotch, resample
from sklearn.utils import shuffle
import scipy


def resample_emg(emg_data, original_fs=200, target_fs=2000):
    num_samples = int(emg_data.shape[0] * target_fs / original_fs)
    return resample(emg_data, num_samples, axis=0)


def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a


def bandpass_filter(data, lowcut=20, highcut=99.99, fs=200, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    return lfilter(b, a, data, axis=0)


def notch_filter(data, notch_freq=50, fs=200, quality_factor=30):
    b, a = iirnotch(notch_freq / (fs / 2), quality_factor)
    return lfilter(b, a, data, axis=0)


def grabmyo_normalize_data(emg_train, emg_val):
    channel_mean = np.mean(emg_train, axis=(0, 2))
    channel_std = np.std(emg_train, axis=(0, 2))
    channel_std[channel_std == 0] = 1e-8
    mean = channel_mean.reshape((1, -1, 1))
    std = channel_std.reshape((1, -1, 1))
    X_train_norm = (emg_train - mean) / std
    X_val_norm = (emg_val - mean) / std
    X_train_norm = np.expand_dims(X_train_norm, axis=1)
    X_val_norm = np.expand_dims(X_val_norm, axis=1)
    return X_train_norm, X_val_norm, mean, std


def grabmyo_normalize_test_data(X_test, mean, std):
    X_test_norm = (X_test - mean) / std
    X_test_norm = np.expand_dims(X_test_norm, axis=1)
    return X_test_norm


def grab_segmentation(emg, cut_length, sliding):
    """
    :param emg: shape [data, channels=8],
    freq 2048 Hz, window 250 ms 512 points, overlap 200 ms 410 points.
    :return: output shape [samples, 16, 512]
    """
    cut_length = int(cut_length)
    sliding = int(sliding)
    emg = emg.T
    NSamples = int((emg.shape[1]-cut_length)//sliding)
    emg_seg = np.zeros([NSamples, 12, cut_length])
    for i in range(NSamples):
        emg_seg[i, :, :] = emg[:, sliding*i:sliding*i+cut_length]
    return emg_seg


def grabmyo_train_val_data_load(args):
    # 60 Hz
    subject = args.subject
    file_path = "datasets/grabmyo/Session1_converted/session1_participant"+str(subject)+".mat"
    source_mat = scipy.io.loadmat(file_path)
    source_mat = source_mat['DATA_WRIST']

    Ngestures = 17
    EMG_train = {}
    for i in [0, 1, 2, 3, 4]:
        EMG_g = {}
        for j in range(Ngestures):
            emg_data = source_mat[i][j]
            emg_data = resample_emg(emg_data, 2048, 2000)
            emg_data = bandpass_filter(emg_data, lowcut=20, highcut=200, fs=2000, order=5)
            emg_data = notch_filter(emg_data, notch_freq=60, fs=2000)
            EMG_g[j] = grab_segmentation(emg_data, 400, 100)  # shape [data * channels]
        EMG_train[i] = EMG_g

    train_x = []
    train_y = []
    for j in range(Ngestures):
        data = []
        for i in [0, 1, 2, 3, 4]:
            emg = EMG_train[i][j]
            data.append(emg)
        tmp = np.concatenate(data, axis=0)
        train_x.append(tmp)
        train_y.append(np.ones(tmp.shape[0]) * j)

    EMG_val = {}
    for i in [5, 6]:
        EMG_g = {}
        for j in range(Ngestures):
            emg_data = source_mat[i][j]
            emg_data = resample_emg(emg_data, 2048, 2000)
            emg_data = bandpass_filter(emg_data, lowcut=20, highcut=200, fs=2000, order=5)
            emg_data = notch_filter(emg_data, notch_freq=60, fs=2000)
            EMG_g[j] = grab_segmentation(emg_data, 400, 100)  # shape [data * channels]
        EMG_val[i] = EMG_g

    val_x = []
    val_y = []
    for j in range(Ngestures):
        data = []
        for i in [5, 6]:
            emg = EMG_val[i][j]
            data.append(emg)
        tmp = np.concatenate(data, axis=0)
        val_x.append(tmp)
        val_y.append(np.ones(tmp.shape[0]) * j)

    train_x = np.concatenate(train_x, axis=0)
    train_y = np.concatenate(train_y, axis=0)
    val_x = np.concatenate(val_x, axis=0)
    val_y = np.concatenate(val_y, axis=0)

    X_train, y_train = shuffle(train_x, train_y, random_state=args.seed)
    X_val, y_val = shuffle(val_x, val_y, random_state=args.seed)

    return X_train, y_train, X_val, y_val


def grabmyo_test_data_load_by_day(args, base_folder="datasets/grabmyo", days=2):
    test_data_by_day = {}  # 存放每一天的 (X_test, y_test)
    for day in range(2, days + 2):
        subject = args.subject
        file_path = base_folder+"/Session"+str(day)+"_converted/session"+str(day)+"_participant" + str(subject) + ".mat"
        source_mat = scipy.io.loadmat(file_path)
        source_mat = source_mat['DATA_WRIST']

        Ngestures = 17
        EMG_test = {}
        for i in range(7):
            EMG_g = {}
            for j in range(Ngestures):
                emg_data = source_mat[i][j]
                emg_data = resample_emg(emg_data, 2048, 2000)
                emg_data = bandpass_filter(emg_data, lowcut=20, highcut=200, fs=2000, order=5)
                emg_data = notch_filter(emg_data, notch_freq=60, fs=2000)
                EMG_g[j] = grab_segmentation(emg_data, 400, 100)  # shape [data * channels]
            EMG_test[i] = EMG_g

        test_x = []
        test_y = []
        for j in range(Ngestures):
            data = []
            for i in range(7):
                emg = EMG_test[i][j]
                data.append(emg)
            tmp = np.concatenate(data, axis=0)
            test_x.append(tmp)
            test_y.append(np.ones(tmp.shape[0]) * j)

        test_x = np.concatenate(test_x, axis=0)
        test_y = np.concatenate(test_y, axis=0)

        test_x, test_y = shuffle(test_x, test_y, random_state=args.seed)

        test_data_by_day[day] = (test_x, test_y)
    return test_data_by_day


