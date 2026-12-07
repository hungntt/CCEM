import time

import torch


class GraphedInputGradients:
    """Replay identical-sized Captum gradient batches with a CUDA graph."""

    def __init__(self):
        self.graph = None
        self.input = None
        self.gradient = None
        self.num_replays = 0

    @staticmethod
    def differentiate(model, x):
        return torch.autograd.grad(model(x).flatten().sum(), x)[0]

    def capture(self, model, source):
        self.input = torch.empty_like(source, memory_format=torch.channels_last).requires_grad_(True)
        with torch.no_grad():
            self.input.copy_(source)
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup), torch.enable_grad():
            reference = self.differentiate(model, self.input)
        torch.cuda.current_stream().wait_stream(warmup)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        start = time.monotonic()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.enable_grad():
            self.gradient = self.differentiate(model, self.input)
        self.graph.replay()
        torch.testing.assert_close(self.gradient, reference, rtol=2e-4, atol=2e-6)
        print(f"Captured and verified FP32 gradient graph for batch {len(source)} in "
              f"{time.monotonic()-start:.1f}s", flush=True)

    def __call__(self, forward_fn, inputs, target_ind=None, additional_forward_args=None):
        if not isinstance(inputs, tuple) or len(inputs) != 1 or target_ind != 0 or additional_forward_args is not None:
            raise ValueError("The gradient graph expects one image tensor and the scalar regression score")
        source = inputs[0]
        if self.graph is None:
            self.capture(forward_fn, source)
        if self.input.shape != source.shape:
            with torch.enable_grad():
                return (self.differentiate(forward_fn, source),)
        with torch.no_grad():
            self.input.copy_(source)
        self.graph.replay()
        self.num_replays += 1
        return (self.gradient.clone(),)
