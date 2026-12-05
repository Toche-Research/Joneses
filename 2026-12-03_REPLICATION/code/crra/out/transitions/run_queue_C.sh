#!/bin/bash
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/../.."
J="julia --project=.."
$J crra_transition.jl moll 8000 200 0.25 2:1,4:0 > out/transitions/log_moll_na8000_T200_dt0.25.txt 2>&1
$J crra_transition.jl joneses 4000 200 0.25 > out/transitions/log_joneses_na4000_T200_dt0.25.txt 2>&1
echo QUEUE_C_DONE
