import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, distribute_tensor, Replicate, Shard

def init_dist():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())


def examine_all_gather(tensor, process_group=None):
    tensor_list = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group=process_group))]
    dist.all_gather(tensor_list=tensor_list, tensor=tensor, group=process_group)
    return tensor_list


def examine_broadcast(tensor, src, process_group=None):
    dist.broadcast(tensor=tensor, src=src, group=process_group)


def examine_reduce(tensor, dst, process_group=None):
    dist.reduce(tensor, dst=dst, group=process_group)
    return tensor


def examine_gather(tensor, dst, process_group=None):
    if dist.get_rank() == dst:
        tensor_list = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group=process_group))]
    else:
        # gather list should not be specified in non-destinatioin ranks
        tensor_list = None
    dist.gather(tensor, gather_list=tensor_list, dst=dst, group=process_group)
    return tensor_list


def examine_all_reduce(tensor, process_group=None):
    dist.all_reduce(tensor, group=process_group)
    return tensor


def examine_scatter(tensor, src, process_group=None):
    if dist.get_rank() == src:
        scatter_list = list(tensor.chunk(dist.get_world_size(group=process_group), dim=0))
    else:
        scatter_list = None
    tensor_buffer = torch.empty(1, tensor.shape[-1]).to(device=tensor.device, dtype=tensor.dtype)
    dist.scatter(tensor_buffer, scatter_list, src=src, group=process_group)
    return tensor_buffer

def examine_reduce_scatter(tensor, process_group=None):
    dist.reduce_scatter()

if __name__ == "__main__":
    init_dist()
    rank = dist.get_rank()
    tensor = torch.zeros((4, 4), device="cuda") + rank

    gathered_tensor = examine_all_gather(tensor=tensor)
    print(f"Rank {rank} step 1 => {torch.cat(gathered_tensor)}", end="\n\n")
    print("========"* 20)
    print()
    dist.barrier()

    if rank in [0, 1]:
        tensor = torch.zeros((4, 4), device="cuda") + rank
    else:
        tensor = torch.zeros((4, 4), device="cuda") + rank
    
    print(f"Rank {rank} input shape :: {tensor.shape}")
    examine_broadcast(tensor=tensor, src=1)
    print(f"Rank {rank} step 1 => {tensor.shape}", end="\n\n")
    print("========"* 20)
    print()
    dist.barrier()
    
    tensor = torch.zeros((4, 4), device="cuda") + rank
    new_tensor = examine_all_reduce(tensor)
    print(f"Rank {rank} step 1 => {new_tensor}", end="\n\n")
    print("========"* 20)
    print()
    dist.barrier()

    if rank in [1, 3,2]:
        new_group = dist.new_group([1,3,2])
        new_tensor = examine_all_reduce(tensor, process_group=new_group)
        print(f"Rank {rank} step 1 => {new_tensor}", end="\n\n")
    print("========"* 20)
    print()
    dist.barrier()

    tensor = torch.zeros((4, 4), device="cuda") + rank
    new_tensor = examine_reduce(tensor, 3)
    if rank in [0, 3]:
        print(f"Rank {rank} REDUCE => {new_tensor}", end="\n\n")
        print("========"* 20)
        print()

    dist.barrier()

    
    tensor = torch.zeros((4, 4), device="cuda") + rank
    new_tensor = examine_gather(tensor, 3)
    if rank in [0, 3]:
        print(f"Rank {rank} GATHER => {new_tensor}", end="\n\n")
        print("========"* 20)
        print()
    dist.barrier()


    tensor = torch.zeros((4, 4), device="cuda") + torch.arange(4).unsqueeze(1).to("cuda")
    new_tensor = examine_scatter(tensor, 3)
    print(f"Rank {rank} SCATTER => {new_tensor}", end="\n\n")
    print("========"* 20)
    print()
    dist.barrier()
    dist.destroy_process_group()
    
