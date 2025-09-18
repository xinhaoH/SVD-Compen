#!/bin/bash

# CUDA_VISIBLE_DEVICES="0" python svd_llm_bias/playground_svd_llm_bias_llama.py --model="/data/llama-2/Llama-2-7b-hf"

CUDA_VISIBLE_DEVICES="0" python playground_opt.py --model="/data/opt-13b"
