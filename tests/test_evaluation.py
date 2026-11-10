import pytest

from training.dataset_utils import read_labels
from training.evaluate_counting import density_bucket, ground_truth_count, metrics


def test_metrics_and_density_boundaries():
    rows=[{"error":-3,"absolute_error":3},{"error":0,"absolute_error":0},{"error":2,"absolute_error":2}]
    result=metrics(rows)
    assert result["mean_absolute_count_error"]==5/3
    assert result["exact_count_accuracy"]==1/3
    assert [density_bucket(n) for n in [0,1,20,21,50,51,100,101,200,201]]==[
        "0 (negative)","1-20","1-20","21-50","21-50","51-100","51-100","101-200","101-200","201+"]
    assert metrics([])["exact_count_accuracy"] is None


def test_missing_labels_not_silently_zero(tmp_path):
    path=tmp_path/"frame.txt"
    with pytest.raises(FileNotFoundError): read_labels(path)
    path.write_text("")
    assert read_labels(path)==[]
    path.write_text("1 0.5 0.5 0.1 0.1")
    with pytest.raises(ValueError): read_labels(path)
    path.write_text("0 0.5 0.5 0.2 0.2")
    assert read_labels(path)==[(.4,.4,.6,.6)]


def test_gt_uses_same_roi_boundary_policy(cfg):
    boxes=[(.2,.2,.3,.3),(.0,.0,.05,.05),(.08,.3,.15,.5)]
    assert ground_truth_count(boxes,(100,100,3),(10,10,90,90),cfg)==1
