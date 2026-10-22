"""Speed-up only: the kernel Langevin steps of one event replayed from a captured CUDA graph.

Same maths as the loop in ``CleanUpdates.kernel_update`` (on a GPU that loop is bound by ~100 small kernel launches per
step).  The random draws come from the graph-safe generator, so they differ from the eager loop's draws.
"""

import torch


def replay_kernel_steps(updates, problem, v, v0_hat, sd, r_k, eta, pre, n_k):
    """Run n_k kernel steps of ``updates`` (a CleanUpdates) from v; one graph is captured per input signature."""
    dev, dt = v.device, v.dtype
    r = problem._sd(sd, v)
    r_k = torch.as_tensor(r_k, device=dev, dtype=dt)
    tau_k = torch.as_tensor(updates.tau_k, device=dev, dtype=dt)
    s_yy, s_ya, s_aa, channels = pre
    inputs = dict(v=v, a_v=v0_hat, eta=eta, r=r, r_k=r_k, tau=tau_k, s_yy=s_yy, s_ya=s_ya, s_aa=s_aa)
    key = (id(problem), bool(updates._noise_on), channels) + tuple(
        (name, tuple(t.shape), t.dtype) for name, t in inputs.items())
    if key not in updates._graphs:
        st = {name: t.detach().clone() for name, t in inputs.items()}   # static buffers the graph reads and writes

        def body():
            pre_st = (st['s_yy'], st['s_ya'], st['s_aa'], channels)
            gv, _ = problem.collapsed_energy_grad(st['v'], st['r'], st['tau'], pre_st)
            st['v'].copy_(updates._k_step(problem, st['v'], gv, st['a_v'], st['r_k'], st['eta']))

        side = torch.cuda.Stream(device=dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):   # warm-up off the capture (cuFFT plans, allocator)
            for _ in range(3):
                body()
        torch.cuda.current_stream(dev).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        updates._graphs[key] = (graph, st)
    graph, st = updates._graphs[key]
    for name, t in inputs.items():
        st[name].copy_(t)
    for _ in range(n_k):
        graph.replay()
    return st['v'].clone()
