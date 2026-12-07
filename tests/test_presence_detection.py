import numpy as np
import pytest

from src.presence_detection import PresenceDetector


@pytest.fixture
def detector():
    return PresenceDetector(min_mask_pixels=50)


@pytest.fixture
def sample_images():
    reference = np.full((40, 40, 3), 120, dtype=np.uint8)
    test = reference.copy()

    labels = np.zeros((40, 40), dtype=np.uint8)
    labels[10:30, 10:30] = 1

    mapping = {1: "test_component"}

    return reference, test, labels, mapping


def test_identical_component_is_present(detector, sample_images):
    reference, test, labels, mapping = sample_images

    results = detector.detect(reference, test, labels, mapping)

    assert len(results) == 1
    assert results[0]["status"] == "PRESENT"


def test_large_visual_difference_is_absent_candidate(
    detector, sample_images
):
    reference, test, labels, mapping = sample_images

    test[10:30, 10:30] = 0

    results = detector.detect(reference, test, labels, mapping)

    assert results[0]["status"] == "ABSENT_CANDIDATE"


def test_empty_mask_is_not_evaluable(detector, sample_images):
    reference, test, labels, mapping = sample_images

    labels[:] = 0

    results = detector.detect(reference, test, labels, mapping)

    assert results[0]["status"] == "NOT_SEGMENTED_IN_MASK"


def test_small_mask_has_insufficient_support(detector, sample_images):
    reference, test, labels, mapping = sample_images

    labels[:] = 0
    labels[10:15, 10:15] = 1

    results = detector.detect(reference, test, labels, mapping)

    assert results[0]["status"] == "INSUFFICIENT_MASK_SUPPORT"


def test_dimension_mismatch_raises_error(detector, sample_images):
    reference, test, labels, mapping = sample_images

    wrong_test = np.zeros((20, 20, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        detector.detect(reference, wrong_test, labels, mapping)
