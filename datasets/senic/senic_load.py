import os
import re
import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter, iirnotch, resample
from sklearn.utils import shuffle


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


def notch_filter(data, notch_freq=50, fs=2000, quality_factor=30):
    b, a = iirnotch(notch_freq / (fs / 2), quality_factor)
    return lfilter(b, a, data, axis=0)


def segment_emg(emg_data, label, window_size=200, stride=50):
    segments = []
    labels = []
    for start in range(0, len(emg_data) - window_size + 1, stride):
        segment = emg_data[start:start + window_size]  # 取窗口内的数据
        if segment.shape[0] == window_size:  # 确保窗口完整
            segments.append(segment)
            labels.append(label)
    return np.array(segments), np.array(labels)


def senic_normalize_data(emg_train, emg_val):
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


def senic_normalize_test_data(X_test, mean, std):
    X_test_norm = (X_test - mean) / std
    X_test_norm = np.expand_dims(X_test_norm, axis=1)
    return X_test_norm


def senic_train_val_data_load(args):
    subject = args.subject
    gesture_mapping = {"rest": 0, "eversion": 1, "fist": 2, "open_hand": 3,
                       "pinch_forefinger": 4, "pinch_middlefinger": 5, "two": 6, "varus": 7,}

    folder_path = "datasets/senic/h"+str(subject)+"/0"
    X_train, y_train = [], []
    X_val, y_val = [], []

    for file_name in os.listdir(folder_path):
        if file_name.endswith(".csv"):
            match = re.match(r"emg_p(\d+)_r(\d+)_(\w+)\.csv", file_name)
            if match:
                i, j, gesture_name = match.groups()
                i = int(i)
                j = int(j)

                file_path = os.path.join(folder_path, file_name)
                df = pd.read_csv(file_path, header=None)
                emg_data = df.to_numpy()
                emg_data = resample_emg(emg_data, 200, 2000)
                emg_data = bandpass_filter(emg_data, lowcut=20, highcut=200, fs=2000, order=5)
                emg_data = notch_filter(emg_data, fs=2000)

                if gesture_name in gesture_mapping:
                    gesture = gesture_mapping[gesture_name]
                    rest_emg = emg_data[:2000]  # rest data
                    gesture_emg = emg_data[6000:]  # gesture data
                    rest_segments, rest_labels = segment_emg(rest_emg, 0, window_size=400, stride=100)
                    gesture_segments, gesture_labels = segment_emg(gesture_emg, gesture, window_size=400, stride=100)
                    if i == 0:
                        if j in [0, 1]:  # 训练集
                            X_train.extend(rest_segments)
                            y_train.extend(rest_labels)
                            X_train.extend(gesture_segments)
                            y_train.extend(gesture_labels)
                        else:  # 验证集
                            X_val.extend(rest_segments)
                            y_val.extend(rest_labels)
                            X_val.extend(gesture_segments)
                            y_val.extend(gesture_labels)

    X_train, y_train = np.array(X_train), np.array(y_train)
    X_val, y_val = np.array(X_val), np.array(y_val)
    X_train = np.transpose(X_train, (0, 2, 1))
    X_val = np.transpose(X_val, (0, 2, 1))
    X_train, y_train = shuffle(X_train, y_train, random_state=args.seed)
    X_val, y_val = shuffle(X_val, y_val, random_state=args.seed)

    return X_train, y_train, X_val, y_val


def senic_test_data_load_by_day(args, base_folder="datasets/senic/h0", days=9):
    gesture_mapping = {
        "rest": 0, "eversion": 1, "fist": 2, "open_hand": 3,
        "pinch_forefinger": 4, "pinch_middlefinger": 5, "two": 6, "varus": 7,
    }
    test_data_by_day = {}
    for day in range(1, days + 1):
        folder_path = os.path.join(base_folder, str(day))
        X_test, y_test = [], []
        for file_name in os.listdir(folder_path):
            if file_name.endswith(".csv"):
                match = re.match(r"emg_p(\d+)_r(\d+)_(\w+)\.csv", file_name)
                if match:
                    i, _, gesture_name = match.groups()
                    i = int(i)
                    file_path = os.path.join(folder_path, file_name)
                    df = pd.read_csv(file_path, header=None)
                    emg_data = df.to_numpy()
                    emg_data = resample_emg(emg_data, 200, 2000)
                    emg_data = bandpass_filter(emg_data, lowcut=20, highcut=200, fs=2000, order=5)
                    emg_data = notch_filter(emg_data, fs=2000)

                    if gesture_name in gesture_mapping:
                        gesture = gesture_mapping[gesture_name]
                        rest_emg = emg_data[:2000]  # rest data
                        gesture_emg = emg_data[6000:]  # gesture data

                        rest_segments, rest_labels = segment_emg(rest_emg, 0, window_size=400, stride=100)
                        gesture_segments, gesture_labels = segment_emg(gesture_emg, gesture, window_size=400,
                                                                       stride=100)

                        if i == 0:
                            X_test.extend(rest_segments)
                            y_test.extend(rest_labels)
                            X_test.extend(gesture_segments)
                            y_test.extend(gesture_labels)
        X_test = np.array(X_test)
        y_test = np.array(y_test)
        X_test = np.transpose(X_test, (0, 2, 1))  # 转为 [样本数, 通道数, 特征数]
        X_test, y_test = shuffle(X_test, y_test, random_state=args.seed)
        test_data_by_day[day] = (X_test, y_test)
    return test_data_by_day


