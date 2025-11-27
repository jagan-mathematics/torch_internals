import torch
import os

def get_dist_info():
    rank = os.environ.get("RANK", -1)
    local_rank = os.environ.get("LOCAL_RANK", -1)
    world_size = os.environ.get("WORLD_SIZE", 1)
    return rank != -1, int(rank), int(local_rank), int(world_size)


def print_0(value):
    rank = os.environ.get("RANK", 0)
    if int(rank) == 0:
        print(value)


def setup():
    is_ddp, rank, local_rank, world_size = get_dist_info()
    print(is_ddp, rank, local_rank, world_size)
    if is_ddp:
        acc = torch.accelerator.current_accelerator()
        backend = torch.distributed.get_default_backend_for_device(acc)
        device = torch.device(f"{acc}:{local_rank}")
        torch.cuda.set_device(device=device)
        torch.distributed.init_process_group(backend=backend, rank=rank, world_size=world_size)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print_0(f"Lauched Distributed Process Group :: {device}")
    return device, is_ddp, rank, local_rank, world_size


def get_local_rank():
    return int(os.environ.get("LOCAL_RANK", 0))


def get_rank():
    return int(os.environ.get("RANK", 0))

def communicate_tensot(tensor, src_rank, dst_rank):
    if torch.distributed.is_initialized():
        if get_rank() == src_rank:
            tensor += 1
            torch.distributed.send(tensor=tensor, dst=dst_rank)
            print(f"Sent tensor {tensor} from rank {src_rank} to rank {dst_rank}")
        elif get_rank() == dst_rank:
            torch.distributed.recv(tensor=tensor, src=src_rank)
            tensor += 1
            print(f"Received tensor {tensor} at rank {dst_rank} from rank {src_rank}")
        else:
            print_0(f"Rank {get_rank()} is neither sender nor receiver.")
    else:
        print_0("Distributed process group is not initialized.")
    return tensor


def communicate_immediate(tensor, src_rank, dst_rank):
    if torch.distributed.is_initialized():
        if get_rank() == src_rank:
            tensor += 1
            torch.sleep(15)
            req = torch.distributed.isend(tensor=tensor, dst=dst_rank)
            req.wait()
            print(f"Sent tensor {tensor} from rank {src_rank} to rank {dst_rank} (immediate)")
        elif get_rank() == dst_rank:
            tensor_aopy = torch.ones(1).to(tensor.device)
            req = torch.distributed.irecv(tensor=tensor_aopy, src=src_rank)
            req.wait()
            tensor_aopy += 1
            tensor.copy_(tensor_aopy)
            print(f"Received tensor {tensor} at rank {dst_rank} from rank {src_rank} (immediate)")
        else:
            print_0(f"Rank {get_rank()} is neither sender nor receiver.")
    else:
        print_0("Distributed process group is not initialized.")
    print("Here")
    return tensor


if __name__ == "__main__":
    device, is_ddp, rank, local_rank, world_size = setup()
    print_0("completed setup")

    tensor = torch.zeros(1).to(device)

    src_rank = 0
    dst_rank = 1

    print_0(f"start communication between rank {src_rank} and rank {dst_rank}")
    tensor = communicate_tensot(tensor, src_rank, dst_rank)
    print(f"Final tensor at rank {local_rank}: {tensor}")

    print()
    print_0(f"start immediate communication between rank {src_rank} and rank {dst_rank}")
    tensor = communicate_tensot(tensor, src_rank, dst_rank)
    print(f"Final tensor at rank {local_rank}: {tensor}")

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()