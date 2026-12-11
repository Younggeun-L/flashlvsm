"""CUDA-graph capture for the renderer.

The profiler said the renderer is launch-bound, not compute-bound: swapping in FP8 cut
CUDA kernel time from 10.60 to 7.77 ms per render (1.36x) while wall clock went the wrong
way, 11.50 to 14.94 ms. GPU occupancy fell from 92% to 52% -- the card was waiting on the
CPU to issue 91 layers' worth of extra launches. Capturing the whole render as one graph
removes that, and is also how `README_SETUP.md`'s reference timings were taken.

Capture needs fixed shapes and fixed addresses. Both hold here: every target renders from
the same token count (keep * 1296) and the same ray map, so one graph serves them all.
"""

import torch


class GraphedRenderer:
    """Capture `rend(tokens, rays)` once, then replay it per target."""

    def __init__(self, rend, n_src, hw=(256, 256), C=768, device="cuda",
                 dtype=torch.bfloat16, warmup=5):
        self.rend = rend
        self.tok = torch.zeros(1, n_src, C, device=device, dtype=dtype)
        self.rays = torch.zeros(1, 1, 6, *hw, device=device)

        # Warm up on a side stream: allocator and any lazy init must settle before the
        # capture, or the graph records one-off work.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                for _ in range(warmup):
                    rend(self.tok, self.rays)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
            with torch.cuda.graph(self.graph):
                self.out = rend(self.tok, self.rays)

    @torch.no_grad()
    def __call__(self, tokens, rays):
        # A graph is bound to the shapes it was captured with; say so plainly rather
        # than letting copy_ report a dimension mismatch from three frames down.
        if rays.shape != self.rays.shape or tokens.shape != self.tok.shape:
            raise ValueError(
                f"graph captured for tokens {tuple(self.tok.shape)} / rays "
                f"{tuple(self.rays.shape)}, called with {tuple(tokens.shape)} / "
                f"{tuple(rays.shape)}; pass hw= to GraphedRenderer")
        self.tok.copy_(tokens)
        self.rays.copy_(rays)
        self.graph.replay()
        return self.out

    def close(self):
        del self.graph, self.out
        torch.cuda.synchronize()
