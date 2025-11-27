import argparse
import torch
import torch.distributed as dist
import os

def main(parser):
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)

    input_tensor = (torch.zeros((world_size, 2), dtype=torch.float32) + torch.arange(world_size).unsqueeze(-1)).cuda()
    output_tensor = torch.empty((world_size, 2), dtype=torch.float32).cuda()
    if not parser.use_scatter:
        dist.all_to_all(list(output_tensor.chunk(world_size, dim=0)), list(input_tensor.chunk(world_size, dim=0))) 
    else:
        for i in range(world_size):
            dist.scatter(output_tensor[i], scatter_list=list(input_tensor[i].chunk(world_size)) if rank == i else None, src=i)
    print(output_tensor)
    return output_tensor


if __name__ == "__main__":
    args = argparse.ArgumentParser(description="reduce-scatter + All gather")
    args.add_argument("--use-scatter", action='store_true', default=False)
    parser = args.parse_args()
    out = main(parser)
    rank = dist.get_rank()
    print(f"Rank {rank} gradient shard: {out}", end="\n\n")
    dist.destroy_process_group()
