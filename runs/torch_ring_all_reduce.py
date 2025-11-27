import torch
import os
import argparse
import time

def get_dist_info():
    """Gets distributed training information from environment variables."""
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    return rank, local_rank, world_size

def setup(device=None, backend=None):
    """Initializes the distributed process group."""
    rank, local_rank, world_size = get_dist_info()

    # Initialize the process group. NCCL is the standard backend for GPU communication.
    if device is None:
        device = torch.accelerator.current_accelerator()
        device = device.type
    
    if backend is None:
        backend = torch.distributed.get_default_backend_for_device(device)
    
    torch.distributed.init_process_group(backend=backend, rank=rank, world_size=world_size)
    if device == "cuda":
        device = torch.device(f"{device}:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device(device)
    print(f"Setting device to {device} for rank {rank}")
    if rank == 0:
        print(f"Initialized Distributed Process Group with {world_size} processes.")
        
    return device, rank, world_size


def get_rank():
    return int(os.environ.get("RANK", 0))

def print_0(value):
    rank = os.environ.get("RANK", 0)
    if int(rank) == 0:
        print(value)

def print_3(value):
    rank = os.environ.get("RANK", 0)
    if int(rank) == 3:
        print(value)


def ring_all_reduce(tensor: torch.Tensor):
    """
    Performs a ring all-reduce operation on the given tensor.
    The tensor is modified in-place.
    """
    rank, _, world_size = get_dist_info()
    
    assert tensor.numel() % world_size == 0, "Tensor size must be divisible by world size."

    left_rank = (rank - 1 + world_size) % world_size
    right_rank = (rank + 1) % world_size
    
    chunks = list(tensor.chunk(world_size))

    for i in range(world_size - 1):
        send_chunk_index = (rank - 1 - i) % world_size
        recv_chunk_index = (rank + (world_size - 2) - i) % world_size
        recv_buffer = torch.empty_like(chunks[recv_chunk_index])
        if rank % 2 == 0:
            send_ref = torch.distributed.isend(chunks[send_chunk_index], right_rank)
            torch.distributed.recv(recv_buffer, left_rank)
        else:
            torch.distributed.recv(recv_buffer, left_rank)
            send_ref = torch.distributed.isend(chunks[send_chunk_index], right_rank)
        send_ref.wait()
        chunks[recv_chunk_index] += recv_buffer



    for i in range(world_size - 1):
        send_chunk_index = (rank - i) % world_size
        recv_chunk_index = (rank + (world_size - 1) - i) % world_size

        recv_buffer = torch.empty_like(chunks[recv_chunk_index])
        if rank % 2 == 0:
            send_ref = torch.distributed.isend(chunks[send_chunk_index], right_rank)
            torch.distributed.recv(recv_buffer, left_rank)
        else:
            torch.distributed.recv(recv_buffer, left_rank)
            send_ref = torch.distributed.isend(chunks[send_chunk_index], right_rank)
        send_ref.wait()
        chunks[recv_chunk_index] = recv_buffer
    return torch.cat(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ring All-Reduce Example")
    parser.add_argument("--tensor-size-multiplier", type=int, default=1, help="Size of the input tensor to be multiplied.")
    parser.add_argument("--device", type=str, default=None, help="Device to use for computation.")
    parser.add_argument("--backend", type=str, default=None, help="Backend for distributed communication.")
    
    args = parser.parse_args()
    device, rank, world_size = setup(args.device, args.backend)

    tensor_size = world_size * args.tensor_size_multiplier
    initial_tensor = torch.arange(rank, 10 * tensor_size, 10).to(device)
    initial_tensor += rank
    print(initial_tensor)
    torch.distributed.barrier()
    scattered_tensor = ring_all_reduce(initial_tensor)

    expected = sum(torch.arange(r, 10 * tensor_size, 10).to(device) + r for r in range(world_size))
    assert torch.allclose(scattered_tensor, expected), "Ring all-reduce result is incorrect."

    print(f"Rank {rank} final tensor: {scattered_tensor}")

    torch.distributed.destroy_process_group()