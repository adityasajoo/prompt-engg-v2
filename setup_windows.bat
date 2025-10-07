@echo off
echo Installing dependencies...
python -m venv venv_windows
call venv_windows\Scripts\activate.bat
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers datasets accelerate pandas numpy matplotlib seaborn
pip install scikit-learn rouge-score sacrebleu bert-score sentencepiece protobuf
echo Setup complete!
pause