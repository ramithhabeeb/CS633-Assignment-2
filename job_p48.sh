#!/bin/bash
#SBATCH --job-name=src_p48
#SBATCH -N 1
#SBATCH --ntasks-per-node=48
#SBATCH --output=src_p48_%j.out
#SBATCH --error=src_p48_%j.err
#SBATCH --partition=cpu
#SBATCH --time=00:10:00

module load compiler/oneapi-2024/mpi
mpicc -O2 -o src src.c -lm

d=7; T=5; seed=1000; F=2; isovalue=500

for execution in {1..5}
do
    echo "===== Execution: $execution ====="

    echo "--- P=48, N=120 ---"
    mpirun -np 48 ./src $d 48 6 4 2 120 120 120 $T $seed $F $isovalue

    echo "--- P=48, N=240 ---"
    mpirun -np 48 ./src $d 48 6 4 2 240 240 240 $T $seed $F $isovalue
done
