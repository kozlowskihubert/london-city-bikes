"""CUDA checks: the installed torch build sees the GPU and gives the same results as the CPU.

Skipped on machines without CUDA. Run them explicitly after changing the environment: `pytest -m gpu`.
"""
import pytest
import torch
from sklearn.preprocessing import MinMaxScaler

from src import predict
from src.model import LinearWeightedMSELoss
from tests.helpers import make_frame, make_loader, make_model

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
]


def test_cuda_build_and_device():
    assert torch.version.cuda is not None, "torch is a CPU-only build"
    assert torch.cuda.device_count() >= 1
    assert torch.backends.cudnn.is_available()


def test_forward_and_backward_on_gpu_match_cpu(small_windows):
    df = make_frame(30)
    x, future, y, cluster_id = next(iter(make_loader(df, MinMaxScaler().fit(df.to_numpy()))))
    model_cpu, model_gpu = make_model(), make_model().cuda()
    criterion = LinearWeightedMSELoss()

    out_cpu = model_cpu(x, future, cluster_id)
    out_gpu = model_gpu(x.cuda(), future.cuda(), cluster_id.cuda())
    torch.testing.assert_close(out_gpu.cpu(), out_cpu, rtol=1e-4, atol=1e-5)

    criterion(out_cpu, y.reshape(out_cpu.shape)).backward()
    criterion(out_gpu, y.cuda().reshape(out_gpu.shape)).backward()
    for (name, p_cpu), p_gpu in zip(model_cpu.named_parameters(), model_gpu.parameters(), strict=True):
        torch.testing.assert_close(p_gpu.grad.cpu(), p_cpu.grad, rtol=1e-3, atol=1e-5, msg=name)


def test_predict_runs_on_gpu(small_windows, monkeypatch):
    monkeypatch.setattr(predict, "DEVICE", torch.device("cuda"))
    df = make_frame(30)
    scaler = MinMaxScaler().fit(df.to_numpy())

    preds, true_vals, _ = predict.predict(make_model().cuda(), make_loader(df, scaler), scalers={0: scaler})
    assert preds.shape == true_vals.shape
