import argparse
import torch
import torch.distributed as dist
import os

def main(parser):
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)

    # Fake gradient tensor produced on each rank
    grads = torch.arange(16, device=device) * (rank + 1)
    print(f"Rank {rank} => {grads}", end="\n\n")

    # Split gradient into chunks for Reduce-Scatter
    chunks = list(grads.chunk(world))

    # Rank will receive only 1 shard
    shard = torch.zeros_like(chunks[0])

    # Reduce-scatter the gradients
    dist.reduce_scatter(shard, chunks, op=dist.ReduceOp.SUM)

    if parser.all_gather:
        tensor_list = [torch.empty_like(shard) for _ in range(dist.get_world_size())]
        dist.all_gather(tensor_list= tensor_list, tensor=shard)
        return torch.cat(tensor_list)
    return shard


if __name__ == "__main__":
    args = argparse.ArgumentParser(description="reduce-scatter + All gather")
    args.add_argument("--all-gather", action='store_true', default=False)
    parser = args.parse_args()
    out = main(parser)
    rank = dist.get_rank()
    print(f"Rank {rank} gradient shard: {out}", end="\n\n")
    dist.destroy_process_group()
