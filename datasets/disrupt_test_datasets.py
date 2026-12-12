from __future__ import annotations
from typing import Dict, Hashable, Tuple
import numpy as np

TestSets = Dict[Hashable, Tuple[np.ndarray, np.ndarray]]

def _validate_ratio(ratio: float) -> None:
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio must be in [0, 1], got {ratio}")


def _number_to_select(num_samples: int, ratio: float) -> int:
    if num_samples == 0 or ratio == 0:
        return 0
    return min(num_samples, max(1, int(round(num_samples * ratio))))


def _selected_indices(
    num_samples: int,
    ratio: float,
    rng: np.random.Generator,
    selection: str,
) -> np.ndarray:
    _validate_ratio(ratio)
    count = _number_to_select(num_samples, ratio)
    if selection == "suffix":
        return np.arange(num_samples - count, num_samples, dtype=np.int64)
    if selection == "random":
        return np.sort(rng.choice(num_samples, size=count, replace=False))
    raise ValueError(f"selection must be 'suffix' or 'random', got {selection!r}")


def abrupt_electrode_shift(test_sets: TestSets, ratio, seed, selection: str = "suffix"):
    transformed = {}
    for stream_index, (day, (X_test, y_test)) in enumerate(test_sets.items()):
        X_shifted = np.asarray(X_test).copy()
        y_copy = np.asarray(y_test).copy()
        if X_shifted.ndim < 3:
            raise ValueError(
                f"X_test for stream {day!r} must have at least 3 dimensions; "
                f"got shape {X_shifted.shape}"
            )
        rng = np.random.default_rng(seed + stream_index)
        indices = _selected_indices(len(X_shifted), ratio, rng, selection)
        if len(indices):
            X_shifted[indices] = np.roll(X_shifted[indices], shift=1, axis=-2)
        transformed[day] = (X_shifted, y_copy)
    return transformed


def gaussian_noise(test_sets, ratio, seed, snr_db=0, selection="suffix"):
    transformed = {}
    for stream_index, (day, (X_test, y_test)) in enumerate(test_sets.items()):
        X_noisy = np.asarray(X_test).copy()
        y_copy = np.asarray(y_test).copy()
        if not np.issubdtype(X_noisy.dtype, np.floating):
            X_noisy = X_noisy.astype(np.float32)
        rng = np.random.default_rng(seed + stream_index)
        indices = _selected_indices(len(X_noisy), ratio, rng, selection)
        if len(indices):
            selected = X_noisy[indices]
            reduce_axes = tuple(range(1, selected.ndim))
            signal_power = np.mean(np.square(selected), axis=reduce_axes, keepdims=True)
            noise_power = signal_power / (10.0 ** (snr_db / 10.0))
            unit_noise = rng.standard_normal(selected.shape)
            unit_power = np.mean(np.square(unit_noise), axis=reduce_axes, keepdims=True)
            scaled_noise = unit_noise * np.sqrt(noise_power / np.maximum(unit_power, 1e-12))
            X_noisy[indices] = selected + scaled_noise.astype(X_noisy.dtype, copy=False)
        transformed[day] = (X_noisy, y_copy)
    return transformed


def class_imbalanced_stream(test_sets, batch_size, dominant_count, seed):
    transformed = {}
    for stream_index, (day, (X_test, y_test)) in enumerate(test_sets.items()):
        X_array = np.asarray(X_test)
        y_array = np.asarray(y_test)
        if len(X_array) != len(y_array):
            raise ValueError(f"X_test and y_test lengths differ for stream {day!r}")
        classes = np.unique(y_array)
        if len(classes) < 2:
            raise ValueError("class imbalance requires at least two gesture classes")

        rng = np.random.default_rng(seed + stream_index)
        class_indices = {label: np.flatnonzero(y_array == label) for label in classes}
        output_indices = []
        num_batches = int(np.ceil(len(y_array) / batch_size))

        for batch_index in range(num_batches):
            current_size = min(batch_size, len(y_array) - batch_index * batch_size)
            dominant_label = classes[batch_index % len(classes)]
            current_dominant_count = min(dominant_count, current_size)
            dominant_indices = rng.choice(
                class_indices[dominant_label], size=current_dominant_count, replace=True
            )

            other_count = current_size - current_dominant_count
            if other_count:
                other_labels = classes[classes != dominant_label]
                sampled_labels = np.resize(
                    rng.permutation(other_labels), other_count
                )
                other_indices = np.array(
                    [rng.choice(class_indices[label]) for label in sampled_labels],
                    dtype=np.int64,
                )
                batch_indices = np.concatenate((dominant_indices, other_indices))
            else:
                batch_indices = np.asarray(dominant_indices)

            # Avoid a fixed within-batch order while retaining the composition.
            output_indices.extend(rng.permutation(batch_indices).tolist())

        output_indices = np.asarray(output_indices, dtype=np.int64)
        transformed[day] = (
            X_array[output_indices].copy(),
            y_array[output_indices].copy(),
        )
    return transformed


def uniformly_poor_batches(test_sets, batch_size, num_batches, seed=1, start_batch=0):
    transformed = {}
    for stream_index, (day, (X_test, y_test)) in enumerate(test_sets.items()):
        X_poor = np.asarray(X_test).copy()
        y_copy = np.asarray(y_test).copy()
        if not np.issubdtype(X_poor.dtype, np.floating):
            X_poor = X_poor.astype(np.float32)
        start = min(start_batch * batch_size, len(X_poor))
        selected_length = 0 if num_batches == 0 else batch_size + (num_batches - 1) * batch_size
        stop = min(start + selected_length, len(X_poor))
        if start < stop:
            rng = np.random.default_rng(seed + stream_index)
            selected = X_poor[start:stop]
            reduce_axes = tuple(range(1, selected.ndim))
            signal_power = np.mean(np.square(selected), axis=reduce_axes, keepdims=True)
            unit_noise = rng.standard_normal(selected.shape)
            unit_power = np.mean(np.square(unit_noise), axis=reduce_axes, keepdims=True)
            replacement = unit_noise * np.sqrt(
                signal_power / np.maximum(unit_power, 1e-12)
            )
            X_poor[start:stop] = replacement.astype(X_poor.dtype, copy=False)
        transformed[day] = (X_poor, y_copy)
    return transformed
