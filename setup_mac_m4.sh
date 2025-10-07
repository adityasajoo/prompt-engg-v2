#!/bin/bash

# Setup script for MacBook M4 with 16GB RAM
# Optimized for Apple Silicon

echo "=================================================="
echo "Prompt Optimization Framework Setup"
echo "MacBook M4 (Apple Silicon) Configuration"
echo "=================================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}✓${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

# Check if running on macOS
if [[ "$OSTYPE" != "darwin"* ]]; then
    print_error "This script is designed for macOS. Exiting."
    exit 1
fi

# Check if running on Apple Silicon
if [[ $(uname -m) != "arm64" ]]; then
    print_warning "This script is optimized for Apple Silicon (M1/M2/M3/M4) but may work on Intel Macs."
fi

print_status "Starting setup for MacBook M4..."

# 1. Check Python installation
echo ""
echo "Checking Python installation..."
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version 2>&1 | grep -Po '(?<=Python )\d+\.\d+')
    print_status "Python $PYTHON_VERSION found"
    
    # Check if Python version is 3.8 or higher
    if (( $(echo "$PYTHON_VERSION >= 3.8" | bc -l) )); then
        print_status "Python version is compatible"
    else
        print_error "Python 3.8 or higher is required"
        echo "Please install a newer version of Python"
        exit 1
    fi
else
    print_error "Python 3 not found"
    echo "Installing Python via Homebrew..."
    
    # Check if Homebrew is installed
    if ! command -v brew &> /dev/null; then
        echo "Installing Homebrew first..."
        /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    fi
    
    brew install python@3.11
fi

# 2. Create virtual environment
echo ""
echo "Setting up Python virtual environment..."

VENV_DIR="venv_prompt_opt"

if [ -d "$VENV_DIR" ]; then
    print_warning "Virtual environment already exists. Removing old environment..."
    rm -rf $VENV_DIR
fi

python3 -m venv $VENV_DIR
print_status "Virtual environment created: $VENV_DIR"

# Activate virtual environment
source $VENV_DIR/bin/activate
print_status "Virtual environment activated"

# 3. Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip wheel setuptools

# 4. Install PyTorch for Apple Silicon
echo ""
echo "Installing PyTorch optimized for Apple Silicon..."

# Install PyTorch with MPS support
pip3 install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cpu

# Verify MPS availability
python3 -c "import torch; print('MPS available:', torch.backends.mps.is_available())" || print_warning "MPS may not be available"

print_status "PyTorch installed with Metal Performance Shaders support"

# 5. Install other dependencies
echo ""
echo "Installing other dependencies..."

# Install transformers and related packages
pip install transformers>=4.35.0
pip install datasets>=2.14.0
pip install accelerate>=0.24.0

# Install bitsandbytes (may need special handling for M1/M2)
print_warning "Installing bitsandbytes (may show warnings on Apple Silicon)..."
pip install bitsandbytes || print_warning "bitsandbytes installation failed - this is expected on Apple Silicon"

# Install data processing and visualization
pip install pandas>=2.0.0
pip install numpy>=1.24.0
pip install matplotlib>=3.7.0
pip install seaborn>=0.12.0

# Install additional utilities
pip install tqdm>=4.65.0
pip install python-dotenv>=1.0.0
pip install scikit-learn>=1.3.0
pip install nltk>=3.8.0
pip install sentencepiece>=0.1.99
pip install protobuf>=3.20.0
pip install einops>=0.7.0
pip install safetensors>=0.4.0

print_status "All dependencies installed"

# 6. Set up Hugging Face
echo ""
echo "Setting up Hugging Face..."

# Check if user has HF token
if [ -z "$HUGGING_FACE_TOKEN" ]; then
    print_warning "HUGGING_FACE_TOKEN not found in environment"
    echo "Some models may require authentication."
    echo "To set up authentication:"
    echo "1. Get your token from https://huggingface.co/settings/tokens"
    echo "2. Run: huggingface-cli login"
    echo "Or set: export HUGGING_FACE_TOKEN=your_token_here"
else
    print_status "Hugging Face token found"
fi

# 7. Download NLTK data
echo ""
echo "Downloading NLTK data..."
python3 -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')" 2>/dev/null || print_warning "NLTK data download failed"

# 8. Create necessary directories
echo ""
echo "Creating project directories..."
mkdir -p prompt_optimization_results
mkdir -p logs
mkdir -p data
print_status "Project directories created"

# 9. System optimization for M4
echo ""
echo "Applying M4-specific optimizations..."

# Create optimization script
cat > optimize_for_m4.py << 'EOF'
import os
import torch

# Set environment variables for optimal performance
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'true'
os.environ['OMP_NUM_THREADS'] = '8'  # Adjust based on M4 cores

# Check device availability
print("Checking available devices...")
print(f"CPU available: True")
print(f"MPS (Metal) available: {torch.backends.mps.is_available()}")
print(f"CUDA available: {torch.cuda.is_available()}")

# Recommend device
if torch.backends.mps.is_available():
    print("\nRecommended device: MPS (Metal Performance Shaders)")
    print("Use device='mps' in your code for GPU acceleration")
else:
    print("\nRecommended device: CPU")
    print("MPS not available - will use CPU")

# Memory recommendations
print("\nMemory Optimization Tips for 16GB RAM:")
print("1. Use batch_size=4 or 8 for optimal performance")
print("2. Enable 8-bit quantization with load_in_8bit=True")
print("3. Use gradient checkpointing if available")
print("4. Clear cache between model loads with torch.mps.empty_cache()")

# Test tensor operation
try:
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        x = torch.ones(1000, 1000, device=device)
        y = x * 2
        print("\n✓ MPS tensor operations working correctly")
    else:
        x = torch.ones(1000, 1000)
        y = x * 2
        print("\n✓ CPU tensor operations working correctly")
except Exception as e:
    print(f"\n✗ Tensor operation test failed: {e}")
EOF

python3 optimize_for_m4.py
rm optimize_for_m4.py

# 10. Create test script
echo ""
echo "Creating test script..."

cat > test_setup.py << 'EOF'
#!/usr/bin/env python3
"""Test script to verify installation"""

import sys
import warnings
warnings.filterwarnings('ignore')

def test_imports():
    """Test if all required packages can be imported"""
    packages = [
        'torch',
        'transformers',
        'datasets',
        'accelerate',
        'pandas',
        'numpy',
        'matplotlib',
        'seaborn',
        'sklearn',
        'nltk'
    ]
    
    failed = []
    for package in packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError as e:
            print(f"✗ {package}: {e}")
            failed.append(package)
    
    return len(failed) == 0

def test_model_loading():
    """Test if a small model can be loaded"""
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        
        print("\nTesting model loading...")
        model_name = "gpt2"  # Small model for testing
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.backends.mps.is_available() else torch.float32
        )
        
        # Test inference
        inputs = tokenizer("Hello, world!", return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(**inputs, max_length=20)
        
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"✓ Model loading and inference successful")
        print(f"  Test output: {result[:50]}...")
        return True
        
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        return False

def main():
    print("="*50)
    print("Testing Prompt Optimization Framework Setup")
    print("="*50)
    
    print("\n1. Testing package imports...")
    imports_ok = test_imports()
    
    print("\n2. Testing model loading...")
    model_ok = test_model_loading()
    
    print("\n" + "="*50)
    if imports_ok and model_ok:
        print("✅ All tests passed! Setup is complete.")
        return 0
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
EOF

# 11. Run test script
echo ""
echo "Running installation test..."
python3 test_setup.py

TEST_RESULT=$?

# 12. Create run configuration
echo ""
echo "Creating optimized run configuration..."

cat > config_m4.json << 'EOF'
{
    "models": [
        "google/flan-t5-small",
        "microsoft/phi-2",
        "facebook/opt-350m"
    ],
    "datasets": [
        "gsm8k",
        "truthful_qa",
        "mmlu"
    ],
    "optimization": {
        "population_size": 10,
        "num_generations": 8,
        "mutation_rate": 0.15,
        "crossover_rate": 0.7,
        "elite_size": 2,
        "tournament_size": 3
    },
    "memory_optimization": {
        "batch_size": 4,
        "max_samples_per_dataset": 50,
        "load_in_8bit": true,
        "gradient_checkpointing": true,
        "clear_cache_between_models": true
    },
    "device_settings": {
        "use_mps": true,
        "fallback_to_cpu": true,
        "num_threads": 8
    }
}
EOF

print_status "Configuration file created: config_m4.json"

# 13. Create quick start script
cat > quick_start.py << 'EOF'
#!/usr/bin/env python3
"""Quick start script with M4 optimizations"""

import json
import sys
import os

# Set environment variables
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'true'

# Load configuration
with open('config_m4.json', 'r') as f:
    config = json.load(f)

print("Starting Prompt Optimization with M4 optimizations...")
print(f"Configuration loaded from config_m4.json")

# Import main module and run
try:
    from prompt_optimizer import main
    sys.argv = [
        'prompt_optimizer.py',
        '--mode', 'single',
        '--model', config['models'][0],
        '--dataset', config['datasets'][0],
        '--population-size', str(config['optimization']['population_size']),
        '--num-generations', str(config['optimization']['num_generations'])
    ]
    main()
except ImportError:
    print("Error: prompt_optimizer.py not found")
    print("Please ensure the main script is in the current directory")
EOF

chmod +x quick_start.py

# 14. Final summary
echo ""
echo "=================================================="
echo "Setup Complete!"
echo "=================================================="

if [ $TEST_RESULT -eq 0 ]; then
    print_status "Installation successful!"
else
    print_warning "Installation completed with warnings"
fi

echo ""
echo "Next steps:"
echo "1. Activate the virtual environment:"
echo "   source $VENV_DIR/bin/activate"
echo ""
echo "2. Run a quick test:"
echo "   python quick_start.py"
echo ""
echo "3. Or run the full framework:"
echo "   python prompt_optimizer.py --mode all"
echo ""
echo "4. For memory-optimized settings (16GB RAM):"
echo "   Use the configuration in config_m4.json"
echo ""
echo "Tips for MacBook M4:"
echo "• MPS acceleration is enabled when available"
echo "• Use smaller batch sizes (4-8) for 16GB RAM"
echo "• Enable 8-bit quantization for larger models"
echo "• Monitor memory usage with Activity Monitor"
echo ""
echo "Happy optimizing! 🚀"