#!/bin/bash

echo "=========================================="
echo "Multi-Metric Evaluation: ROUGE+BLEU+BERTScore"
echo "Models: BART-Large-CNN | Pegasus | FLAN-T5-Large"
echo "=========================================="

MODELS=("facebook/bart-large-cnn" "google/pegasus-cnn_dailymail" "google/flan-t5-large")
DATASETS=("samsum" "cnn_dailymail" "billsum")

GENERATIONS=8
POP_SIZE=8

clear_memory() {
    python3 << PYTHON
import gc
import torch
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
if torch.backends.mps.is_available():
    torch.mps.empty_cache()
PYTHON
    sleep 3
}

TOTAL_RUNS=$((${#MODELS[@]} * ${#DATASETS[@]}))
CURRENT_RUN=0

echo "Installing evaluation libraries..."
pip install -q rouge-score sacrebleu bert-score

for dataset in "${DATASETS[@]}"; do
    echo ""
    echo "=========================================="
    echo "CASE: Dataset = $dataset"
    echo "=========================================="
    
    for model in "${MODELS[@]}"; do
        CURRENT_RUN=$((CURRENT_RUN + 1))
        echo ""
        echo "Run $CURRENT_RUN/$TOTAL_RUNS: $model on $dataset"
        
        clear_memory
        
        python3 prompt_optimizer.py \
            --mode single \
            --model "$model" \
            --dataset "$dataset" \
            --num-generations $GENERATIONS \
            --population-size $POP_SIZE \
            --mutation-rate 0.15
        
        if [ $? -eq 0 ]; then
            echo "✓ SUCCESS"
        else
            echo "✗ FAILED"
        fi
        
        sleep 10
    done
done

echo ""
echo "=========================================="
echo "GENERATING CASE-WISE RESULTS"
echo "=========================================="

python3 generate_case_wise.py \
    --results-dir prompt_optimization_results \
    --output-dir case_wise_results

echo ""
echo "=========================================="
echo "COMPLETE!"
echo "=========================================="
echo ""
echo "Results structure:"
echo "  case_wise_results/"
echo "    ├── case_1_samsum/"
echo "    │   ├── report.md (ROUGE, BLEU, BERTScore)"
echo "    │   └── plots/"
echo "    │       ├── 1_llm_comparison.png"
echo "    │       ├── 2_strategy_analysis.png"
echo "    │       ├── 3_generation_evolution.png"
echo "    │       ├── 4_mutation_impact.png"
echo "    │       ├── 5_convergence.png"
echo "    │       └── 6_metric_breakdown.png"
echo "    ├── case_2_cnn_dailymail/ (same structure)"
echo "    └── case_3_billsum/ (same structure)"
