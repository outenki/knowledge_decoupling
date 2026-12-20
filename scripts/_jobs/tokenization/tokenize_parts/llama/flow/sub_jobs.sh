#! /bin/bash 

for i in {0..50}; do
    echo "Submitting job for tokenize_llama_job_${i}.sh"
    qsub tokenize_llama_job_${i}.sh
done
