@echo off
setlocal enabledelayedexpansion
call venv_windows\Scripts\activate.bat

set MODELS=openai/gpt-oss-20b xai-org/grok-2 facebook/bart-large-cnn google/pegasus-large
set DATASETS=samsum cnn_dailymail billsum
set RUN=0

for %%D in (%DATASETS%) do (
    for %%M in (%MODELS%) do (
        set /a RUN+=1
        echo Run !RUN!/12: %%M on %%D
        python prompt_optimizer_windows.py --mode single --model "%%M" --dataset "%%D" --num-generations 15 --population-size 20
        timeout /t 10 /nobreak >nul
    )
)

python generate_case_wise.py
echo Complete!
pause