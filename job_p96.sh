#!/bin/bash
#SBATCH --job-name=src_p96
#SBATCH -N 2
#SBATCH --ntasks-per-node=48
#SBATCH --output=src_p96_%j.out
#SBATCH --error=src_p96_%j.err
#SBATCH --partition=cpu
#SBATCH --time=00:10:00

module load compiler/oneapi-2024/mpi
mpicc -O2 -o src src.c -lm

d=7; T=5; seed=1000; F=2; isovalue=500

for execution in {1..5}
do
    echo "===== Execution: $execution ====="

    echo "--- P=96, N=120 ---"
    mpirun -np 96 ./src $d 48 6 4 4 120 120 120 $T $seed $F $isovalue

    echo "--- P=96, N=240 ---"
    mpirun -np 96 ./src $d 48 6 4 4 240 240 240 $T $seed $F $isovalue
done
