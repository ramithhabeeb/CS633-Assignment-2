#!/bin/bash
#SBATCH --job-name=src_p64
#SBATCH -N 2
#SBATCH --ntasks-per-node=32
#SBATCH --output=src_p64_%j.out
#SBATCH --error=src_p64_%j.err
#SBATCH --partition=cpu
#SBATCH --time=00:10:00

module load compiler/oneapi-2024/mpi
mpicc -O2 -o src src.c -lm

d=7; T=5; seed=1000; F=2; isovalue=500

for execution in {1..5}
do
    echo "===== Execution: $execution ====="

    echo "--- P=64, N=120 ---"
    mpirun -np 64 ./src $d 32 4 4 4 120 120 120 $T $seed $F $isovalue

    echo "--- P=64, N=240 ---"
    mpirun -np 64 ./src $d 32 4 4 4 240 240 240 $T $seed $F $isovalue
done
