#!/bin/bash
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/../.."
J="julia --project=.."
$J crra_transition_checks.jl 2000 > out/transitions/log_checks_na2000.txt 2>&1
echo QUEUE_D_DONE
