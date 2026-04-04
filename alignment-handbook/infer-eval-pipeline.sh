# !/bin/bash

bash merge-infer-parallel.sh "$@"
status=$?

if [ $status -ne 0 ]; then
    echo "Inference failed with exit code $status"
    exit $status
fi

bash uni_eval.sh "$@"
status=$?

if [ $status -ne 0 ]; then
    echo "Evaluation failed with exit code $status"
    exit $status
fi