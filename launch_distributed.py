#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Launch script for distributed training across multiple GPUs.
"""

import os
import sys
import subprocess

def main():
    # Get command line args excluding the script name
    args = sys.argv[1:]

    # Count available GPUs
    num_gpus = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader']
    ).decode('utf-8').count('\n')

    if num_gpus <= 1:
        print("No multiple GPUs detected. Running in single GPU mode.")
        cmd = ['python', 'main.py'] + args
        subprocess.call(cmd)
        return

    print(f"Launching distributed training on {num_gpus} GPUs")

    # Add distributed flag if not present
    if '--distributed' not in args:
        args.append('--distributed')

    # Set up environment for pytorch distributed
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'

    # Launch processes
    processes = []
    for rank in range(num_gpus):
        cmd = [
            'python', '-m', 'torch.distributed.launch',
            f'--nproc_per_node={num_gpus}',
            f'--node_rank=0',
            f'--nnodes=1',
            'main.py'
        ] + args

        env = os.environ.copy()
        env['RANK'] = str(rank)
        env['LOCAL_RANK'] = str(rank)
        env['WORLD_SIZE'] = str(num_gpus)

        process = subprocess.Popen(cmd, env=env)
        processes.append(process)

    # Wait for all processes to complete
    for process in processes:
        process.wait()

if __name__ == '__main__':
    main()
