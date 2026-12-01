"""Profiles a few GPU EP training steps and prints where the time goes.

    python profile_step.py --edges GRAPH [--features FEATURES] [--graph-cache PATH] \
        [--steps 5] [any ep_gpu.train option, e.g. --attention-heads 4 --batch-size 1024
                     --loss "starspace(gamma=0.1, negatives=12)"]
"""
import argparse
import os
import sys
from dataclasses import fields

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ep_gpu import data  # noqa: E402
from ep_gpu.train import (Config, Context, add_config_arguments, build, build_lists, check, listwise,  # noqa: E402
                          node_losses, set_precision, weigh)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--edges", required=True)
    p.add_argument("--features", default=None)
    p.add_argument("--graph-cache", default=None)
    p.add_argument("--namespace", default="node_type")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--rows", type=int, default=25)
    add_config_arguments(p)
    args = p.parse_args()
    cfg = Config(**{f.name: getattr(args, f.name) for f in fields(Config)})
    check(cfg)
    graph = (data.load_cached(args.graph_cache, args.edges, args.features, namespace=args.namespace)
             if args.graph_cache else data.load(args.edges, args.features, namespace=args.namespace))
    device = torch.device(cfg.device)
    set_precision(cfg, device)
    g = graph.to(device)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    model, sparse_opt, dense_opt = build(cfg, g.num_features, device, gen)
    lists = build_lists(args.edges, graph, cfg).to(device) if listwise(cfg) else None
    ctx = Context.build(g, cfg, lists)
    updates = iter(range(1, args.warmup + args.steps + 1))

    def step():
        nodes = torch.randint(0, g.num_nodes, (cfg.batch_size,), device=device, generator=gen)
        sparse_opt.zero_grad()
        if dense_opt is not None:
            dense_opt.zero_grad()
        loss = weigh(node_losses(model, g, nodes, cfg, gen, ctx), nodes, cfg, ctx).sum()
        loss.backward()
        sparse_opt.step(next(updates))
        if dense_opt is not None:
            dense_opt.step()

    for _ in range(args.warmup):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    with profile(activities=activities) as prof:
        for _ in range(args.steps):
            step()
        if device.type == "cuda":
            torch.cuda.synchronize()
    sort = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"
    print(prof.key_averages().table(sort_by=sort, row_limit=args.rows))
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if device.type == "cuda" else "")


if __name__ == "__main__":
    main()
